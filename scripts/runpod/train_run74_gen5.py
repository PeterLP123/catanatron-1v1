"""Run 74: High-Scale Pure On-Policy Gen-4 -> Gen-5 Rust NNUE + Knowledge Distillation.

Designed for RunPod (high-vCPU + CUDA GPU) and local smoke testing:
1. Gen-4: Collect pure on-policy RN-v2 (2,140 Elo) 132-feature midgame + RCT opening
   games in resumable shards, train a wider 5-model Mid+Open ensemble on GPU, sweep
   hybrid weights, and run an untouched mirrored holdout vs RN-v2.
2. Gen-5: Collect pure on-policy Gen-4 midgame + RCT opening games in resumable shards,
   pool Gen-4 + Gen-5 (2.0x weight on Gen-5), train a 5-model Gen-5 Mid+Open ensemble.
3. Distillation: Distill the 5-model Gen-5 ensemble soft logits + hard outcomes into a
   fast single Midgame net (384x128) + single Opening net (256x96) for ~1.5-2 ms play.
4. Untouched mirrored Rust holdouts vs RN-v2, RN-v1, and Rust P V2.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import catan_rs
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IN_DIM = 132
REPO_ROOT = Path(__file__).resolve().parents[2]
PLAYERS_DIR = REPO_ROOT / "catanatron" / "catanatron" / "players"

RN_V2_MID_W = (1.0, 18.0)
RN_V2_OPEN_W = (0.5, 20.0)
RN_V1_MID_W = (1.0, 12.0)
RN_V1_OPEN_W = (1.0, 15.0)


def elo_from_wr(wr: float) -> float:
    wr_c = min(max(wr, 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(wr_c / (1.0 - wr_c))


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


class ResNnueMLP(nn.Module):
    def __init__(self, in_dim: int = IN_DIM, h1: int = 256, h2: int = 128, dropout: float = 0.06):
        super().__init__()
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3_win = nn.Linear(h2, 1)
        self.fc3_vp = nn.Linear(h2, 1)
        self.skip_win = nn.Linear(in_dim, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward_win_logit(self, x: torch.Tensor) -> torch.Tensor:
        a1 = self.drop(F.relu(self.fc1(x)))
        a2 = self.drop(F.relu(self.fc2(a1)))
        return (self.fc3_win(a2) + self.skip_win(x)).squeeze(-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a1 = self.drop(F.relu(self.fc1(x)))
        a2 = self.drop(F.relu(self.fc2(a1)))
        logit = (self.fc3_win(a2) + self.skip_win(x)).squeeze(-1)
        vp = self.fc3_vp(a2).squeeze(-1)
        return logit, vp


def export_folded_nnue(model: ResNnueMLP, mean: np.ndarray, raw_std: np.ndarray) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        w1 = model.fc1.weight.detach().cpu().numpy().astype(np.float64)
        b1 = model.fc1.bias.detach().cpu().numpy().astype(np.float64)
        w2 = model.fc2.weight.detach().cpu().numpy().astype(np.float64)
        b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float64)
        w3 = model.fc3_win.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)
        b3 = float(model.fc3_win.bias.detach().cpu().numpy().reshape(-1)[0])
        w_skip = model.skip_win.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)

    rs = raw_std.astype(np.float64)
    inv_std = np.where(rs < 1e-3, 0.0, 1.0 / np.maximum(rs, 1e-3))
    mu = mean.astype(np.float64)
    w1_f = w1 * inv_std[None, :]
    b1_f = b1 - w1_f @ mu
    w_skip_f = w_skip * inv_std
    b3_f = b3 - float(w_skip_f @ mu)

    return {
        "in_dim": int(model.in_dim),
        "h1": int(model.h1),
        "h2": int(model.h2),
        "w1": w1_f.astype(np.float32).reshape(-1).tolist(),
        "b1": b1_f.astype(np.float32).tolist(),
        "w2": w2.astype(np.float32).reshape(-1).tolist(),
        "b2": b2.astype(np.float32).tolist(),
        "w3": w3.astype(np.float32).tolist(),
        "b3": float(np.float32(b3_f)),
        "w_skip": w_skip_f.astype(np.float32).tolist(),
    }


def load_rn_single(cfg: dict[str, Any]) -> catan_rs.RustNnue:
    return catan_rs.RustNnue(
        int(cfg["h1"]),
        int(cfg["h2"]),
        [float(x) for x in cfg["w1"]],
        [float(x) for x in cfg["b1"]],
        [float(x) for x in cfg["w2"]],
        [float(x) for x in cfg["b2"]],
        [float(x) for x in cfg["w3"]],
        float(cfg["b3"]),
        [float(x) for x in cfg["w_skip"]] if cfg.get("w_skip") else None,
    )


def load_rn_list_from_json(path: Path) -> list[catan_rs.RustNnue]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "models" in payload:
        return [load_rn_single(m) for m in payload["models"]]
    return [load_rn_single(payload)]


def rust_nnue_eval_batch(cfgs: list[dict[str, Any]], X: np.ndarray, device: torch.device, batch_size: int = 32768) -> np.ndarray:
    """Evaluate folded NNUE ensemble logits on GPU/CPU in batches (exact match to Rust)."""
    out = np.zeros(len(X), dtype=np.float32)
    models_t = []
    for cfg in cfgs:
        h1, h2 = int(cfg["h1"]), int(cfg["h2"])
        in_dim = int(cfg.get("in_dim", IN_DIM))
        w1 = torch.tensor(cfg["w1"], dtype=torch.float32, device=device).view(h1, in_dim)
        b1 = torch.tensor(cfg["b1"], dtype=torch.float32, device=device)
        w2 = torch.tensor(cfg["w2"], dtype=torch.float32, device=device).view(h2, h1)
        b2 = torch.tensor(cfg["b2"], dtype=torch.float32, device=device)
        w3 = torch.tensor(cfg["w3"], dtype=torch.float32, device=device)
        b3 = float(cfg["b3"])
        ws = torch.tensor(cfg["w_skip"], dtype=torch.float32, device=device) if cfg.get("w_skip") else None
        models_t.append((w1, b1, w2, b2, w3, b3, ws))

    inv_n = 1.0 / len(models_t)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).to(device, non_blocking=True)
            acc = torch.zeros(xb.shape[0], dtype=torch.float32, device=device)
            for w1, b1, w2, b2, w3, b3, ws in models_t:
                a1 = F.relu(F.linear(xb, w1, b1))
                a2 = F.relu(F.linear(a1, w2, b2))
                logit = (a2 @ w3) + b3
                if ws is not None:
                    logit = logit + (xb @ ws)
                acc = acc + logit
            out[start : start + batch_size] = (acc * inv_n).cpu().numpy()
    return out


def collect_mid_sharded(
    shards_dir: Path,
    tag: str,
    total_games: int,
    shard_size: int,
    base_seed: int,
    gid_offset: int,
    mid_p: list[float],
    open_p: list[float],
    mid_nnue: list[catan_rs.RustNnue] | catan_rs.RustNnue,
    open_nnue: list[catan_rs.RustNnue] | catan_rs.RustNnue,
    spsa_w: float,
    nnue_w: float,
    open_spsa_w: float,
    open_nnue_w: float,
    beam_width: int = 10,
    max_depth: int = 4,
    open_eps: float = 0.20,
    mid_eps: float = 0.12,
    samples_per_game: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / shard_size))
    xs, yws, yvs, gids = [], [], [], []
    done_games = 0
    t_all = time.time()

    for s_idx in range(n_shards):
        g_this = min(shard_size, total_games - done_games)
        if g_this <= 0:
            break
        shard_path = shards_dir / f"{tag}_s{s_idx:03d}_n{g_this}.npz"
        if shard_path.exists():
            d = np.load(shard_path)
            xs.append(d["X"])
            yws.append(d["y_win"])
            yvs.append(d["y_vp"])
            gids.append(d["game_ids"].astype(np.uint64) + gid_offset + done_games)
            done_games += g_this
            print(f"  [{tag}] loaded cached shard {s_idx+1}/{n_shards} ({done_games:,}/{total_games:,} games)", flush=True)
            continue

        seed = base_seed + s_idx * 10_000_000
        res = catan_rs.collect_selfplay_data(
            mid_p,
            open_params=open_p,
            mid_nnue=mid_nnue,
            open_nnue=open_nnue,
            spsa_weight=spsa_w,
            nnue_weight=nnue_w,
            open_spsa_weight=open_spsa_w,
            open_nnue_weight=open_nnue_w,
            num_games=g_this,
            seed=seed,
            beam_width=beam_width,
            max_depth=max_depth,
            open_eps=open_eps,
            mid_eps=mid_eps,
            samples_per_game=samples_per_game,
        )
        X = np.frombuffer(res["features_bytes"], dtype=np.float32).reshape(-1, IN_DIM).copy()
        yw = np.frombuffer(res["y_win_bytes"], dtype=np.float32).copy()
        yv = np.frombuffer(res["y_vp_diff_bytes"], dtype=np.float32).copy()
        gid = np.frombuffer(res["game_ids_bytes"], dtype=np.uint32).copy()
        tmp_path = shard_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_path, X=X, y_win=yw, y_vp=yv, game_ids=gid)
        tmp_path.replace(shard_path)

        xs.append(X)
        yws.append(yw)
        yvs.append(yv)
        gids.append(gid.astype(np.uint64) + gid_offset + done_games)
        done_games += g_this
        gps = g_this / max(res["elapsed_sec"], 1e-6)
        rem_s = (total_games - done_games) / max(gps, 1e-6)
        print(
            f"  [{tag}] shard {s_idx+1}/{n_shards}: {len(X):,} rows in {res['elapsed_sec']:.1f}s "
            f"({gps:.1f} g/s) | total {done_games:,}/{total_games:,} | ETA {rem_s/60:.1f}m",
            flush=True,
        )

    X_all = np.concatenate(xs, axis=0)
    yw_all = np.concatenate(yws, axis=0)
    yv_all = np.concatenate(yvs, axis=0)
    gid_all = np.concatenate(gids, axis=0)
    print(f"  [{tag}] READY: {len(X_all):,} rows from {done_games:,} games ({time.time()-t_all:.1f}s wall)", flush=True)
    return X_all, yw_all, yv_all, gid_all


def collect_open_sharded(
    shards_dir: Path,
    tag: str,
    total_games: int,
    shard_size: int,
    base_seed: int,
    gid_offset: int,
    mid_p: list[float],
    open_p: list[float],
    mid_nnue: list[catan_rs.RustNnue] | catan_rs.RustNnue,
    spsa_w: float,
    nnue_w: float,
    beam_width: int = 10,
    max_depth: int = 4,
    top_k_open: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / shard_size))
    xs, yws, yvs, gids = [], [], [], []
    done_games = 0
    t_all = time.time()

    for s_idx in range(n_shards):
        g_this = min(shard_size, total_games - done_games)
        if g_this <= 0:
            break
        shard_path = shards_dir / f"{tag}_s{s_idx:03d}_n{g_this}.npz"
        if shard_path.exists():
            d = np.load(shard_path)
            xs.append(d["X"])
            yws.append(d["y_win"])
            yvs.append(d["y_vp"])
            gids.append(d["game_ids"].astype(np.uint64) + gid_offset + done_games)
            done_games += g_this
            print(f"  [{tag}] loaded cached shard {s_idx+1}/{n_shards} ({done_games:,}/{total_games:,} games)", flush=True)
            continue

        seed = base_seed + s_idx * 10_000_000
        res = catan_rs.collect_opening_rct_data(
            mid_p,
            open_params=open_p,
            mid_nnue=mid_nnue,
            spsa_weight=spsa_w,
            nnue_weight=nnue_w,
            num_games=g_this,
            seed=seed,
            beam_width=beam_width,
            max_depth=max_depth,
            top_k_open=top_k_open,
        )
        X = np.frombuffer(res["features_bytes"], dtype=np.float32).reshape(-1, IN_DIM).copy()
        yw = np.frombuffer(res["y_win_bytes"], dtype=np.float32).copy()
        yv = np.frombuffer(res["y_vp_diff_bytes"], dtype=np.float32).copy()
        gid = np.frombuffer(res["game_ids_bytes"], dtype=np.uint32).copy()
        tmp_path = shard_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp_path, X=X, y_win=yw, y_vp=yv, game_ids=gid)
        tmp_path.replace(shard_path)

        xs.append(X)
        yws.append(yw)
        yvs.append(yv)
        gids.append(gid.astype(np.uint64) + gid_offset + done_games)
        done_games += g_this
        gps = g_this / max(res["elapsed_sec"], 1e-6)
        rem_s = (total_games - done_games) / max(gps, 1e-6)
        print(
            f"  [{tag}] shard {s_idx+1}/{n_shards}: {len(X)//2:,} games in {res['elapsed_sec']:.1f}s "
            f"({gps:.1f} g/s) | total {done_games:,}/{total_games:,} | ETA {rem_s/60:.1f}m",
            flush=True,
        )

    X_all = np.concatenate(xs, axis=0)
    yw_all = np.concatenate(yws, axis=0)
    yv_all = np.concatenate(yvs, axis=0)
    gid_all = np.concatenate(gids, axis=0)
    print(f"  [{tag}] READY: {len(X_all)//2:,} paired opening games ({time.time()-t_all:.1f}s wall)", flush=True)
    return X_all, yw_all, yv_all, gid_all


def _to_training_device(arr: np.ndarray, device: torch.device, keep_on_gpu: bool) -> torch.Tensor:
    t = torch.from_numpy(arr)
    return t.to(device, non_blocking=True) if keep_on_gpu else t


def train_mid_model(
    X: np.ndarray,
    y_win: np.ndarray,
    y_vp: np.ndarray,
    weights: np.ndarray,
    game_ids: np.ndarray,
    h1: int,
    h2: int,
    seed: int,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    weight_decay: float = 8e-4,
    dropout: float = 0.06,
    val_mod: int = 0,
    tag: str = "Mid",
    teacher_logits: np.ndarray | None = None,
    distill_alpha: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    val_mask = (game_ids % 10) == val_mod
    tr_mask = ~val_mask
    if not val_mask.any():
        val_mask[: max(1, len(X) // 10)] = True
        tr_mask = ~val_mask

    X_tr_raw = X[tr_mask]
    mean = X_tr_raw.mean(axis=0)
    raw_std = X_tr_raw.std(axis=0)
    inv_s = np.where(raw_std < 1e-3, 0.0, 1.0 / np.maximum(raw_std, 1e-3))

    X_tr_norm = ((X_tr_raw - mean) * inv_s).astype(np.float32)
    X_va_norm = ((X[val_mask] - mean) * inv_s).astype(np.float32)
    yw_tr_np = y_win[tr_mask].astype(np.float32)
    yv_tr_np = y_vp[tr_mask].astype(np.float32)
    w_tr_np = weights[tr_mask].astype(np.float32)
    yw_va_np = y_win[val_mask].astype(np.float32)
    w_va_np = weights[val_mask].astype(np.float32)
    hi_va = w_va_np > 1.25
    if not hi_va.any():
        hi_va = np.ones(len(w_va_np), dtype=bool)

    keep_on_gpu = device.type == "cuda" and len(X_tr_norm) <= 6_000_000
    X_tr_t = _to_training_device(X_tr_norm, device, keep_on_gpu)
    yw_tr_t = _to_training_device(yw_tr_np, device, keep_on_gpu)
    yv_tr_t = _to_training_device(yv_tr_np, device, keep_on_gpu)
    w_tr_t = _to_training_device(w_tr_np, device, keep_on_gpu)
    tp_tr_t = None
    if teacher_logits is not None:
        tp_np = (1.0 / (1.0 + np.exp(-np.clip(teacher_logits[tr_mask], -30.0, 30.0)))).astype(np.float32)
        tp_tr_t = _to_training_device(tp_np, device, keep_on_gpu)

    X_va_t = torch.from_numpy(X_va_norm).to(device)
    yw_va_t = torch.from_numpy(yw_va_np).to(device)
    hi_va_t = torch.from_numpy(hi_va).to(device)

    model = ResNnueMLP(in_dim=IN_DIM, h1=h1, h2=h2, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    n_tr = len(X_tr_norm)
    best_score = 1e9
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device if keep_on_gpu else torch.device("cpu"))
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_t[idx] if keep_on_gpu else X_tr_t[idx].to(device, non_blocking=True)
            ywb = yw_tr_t[idx] if keep_on_gpu else yw_tr_t[idx].to(device, non_blocking=True)
            yvb = yv_tr_t[idx] if keep_on_gpu else yv_tr_t[idx].to(device, non_blocking=True)
            wb = w_tr_t[idx] if keep_on_gpu else w_tr_t[idx].to(device, non_blocking=True)

            logit, vp_pred = model(xb)
            bce_hard = F.binary_cross_entropy_with_logits(logit, ywb, reduction="none")
            if tp_tr_t is not None:
                tpb = tp_tr_t[idx] if keep_on_gpu else tp_tr_t[idx].to(device, non_blocking=True)
                bce_soft = F.binary_cross_entropy_with_logits(logit, tpb, reduction="none")
                bce = (1.0 - distill_alpha) * bce_hard + distill_alpha * bce_soft
            else:
                bce = bce_hard
            hub = F.smooth_l1_loss(vp_pred, yvb, beta=0.25, reduction="none")
            loss = ((bce + 0.45 * hub) * wb).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logit = model.forward_win_logit(X_va_t)
            va_bce_all = float(F.binary_cross_entropy_with_logits(va_logit, yw_va_t).item())
            va_bce_hi = float(F.binary_cross_entropy_with_logits(va_logit[hi_va_t], yw_va_t[hi_va_t]).item())
            score = 0.4 * va_bce_all + 0.6 * va_bce_hi
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, max(2, epochs // 2), epochs):
            va_prob = torch.sigmoid(va_logit).detach().cpu().numpy()
            va_auc_all = roc_auc_fast(yw_va_np, va_prob)
            va_auc_hi = roc_auc_fast(yw_va_np[hi_va], va_prob[hi_va])
            print(
                f"  [{tag} {h1}x{h2} s{seed} f{val_mod}] ep {ep:2d}/{epochs}: "
                f"bce={va_bce_all:.4f} (auc={va_auc_all:.4f}) | hi_bce={va_bce_hi:.4f} (auc={va_auc_hi:.4f}) "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_logit_t = model.forward_win_logit(X_va_t)
        va_bce_all = float(F.binary_cross_entropy_with_logits(va_logit_t, yw_va_t).item())
        va_bce_hi = float(F.binary_cross_entropy_with_logits(va_logit_t[hi_va_t], yw_va_t[hi_va_t]).item())
        va_logit_np = va_logit_t.detach().cpu().numpy()
        va_prob = 1.0 / (1.0 + np.exp(-np.clip(va_logit_np, -30.0, 30.0)))
        va_auc_all = roc_auc_fast(yw_va_np, va_prob)
        va_auc_hi = roc_auc_fast(yw_va_np[hi_va], va_prob[hi_va])

    exported = export_folded_nnue(model, mean, raw_std)
    rn = load_rn_single(exported)
    X_va_raw = X[val_mask]
    n_chk = min(64, len(X_va_raw))
    max_err = max(abs(float(va_logit_np[i]) - float(rn.eval_features(X_va_raw[i].tolist()))) for i in range(n_chk))
    print(
        f"  [{tag} {h1}x{h2} s{seed} parity] max |py-rust|={max_err:.2e} | "
        f"best bce={va_bce_all:.4f} auc={va_auc_all:.4f} hi_auc={va_auc_hi:.4f}",
        flush=True,
    )
    assert max_err < 1e-3, f"PyTorch/Rust parity failure: {max_err}"

    return (
        exported,
        {
            "h1": h1,
            "h2": h2,
            "seed": seed,
            "val_mod": val_mod,
            "val_bce_all": va_bce_all,
            "val_auc_all": va_auc_all,
            "val_bce_hi": va_bce_hi,
            "val_auc_hi": va_auc_hi,
            "parity_err": max_err,
        },
        va_logit_np,
        yw_va_np,
    )


def train_open_model(
    X: np.ndarray,
    y_win: np.ndarray,
    y_vp: np.ndarray,
    weights: np.ndarray,
    game_ids: np.ndarray,
    h1: int,
    h2: int,
    seed: int,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    weight_decay: float = 1.5e-3,
    dropout: float = 0.12,
    val_mod: int = 0,
    tag: str = "Open",
    teacher_anti_logits: np.ndarray | None = None,
    distill_alpha: float = 0.5,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X0, X1 = X[0::2], X[1::2]
    y0, vp0 = y_win[0::2], y_vp[0::2]
    w0, gids = weights[0::2], game_ids[0::2]

    val_mask = (gids % 10) == val_mod
    tr_mask = ~val_mask
    if not val_mask.any():
        val_mask[: max(1, len(X0) // 10)] = True
        tr_mask = ~val_mask

    X_tr_all = np.concatenate([X0[tr_mask], X1[tr_mask]], axis=0)
    mean = X_tr_all.mean(axis=0)
    raw_std = X_tr_all.std(axis=0)
    inv_s = np.where(raw_std < 1e-3, 0.0, 1.0 / np.maximum(raw_std, 1e-3))

    X0_tr_np = ((X0[tr_mask] - mean) * inv_s).astype(np.float32)
    X1_tr_np = ((X1[tr_mask] - mean) * inv_s).astype(np.float32)
    y0_tr_np = y0[tr_mask].astype(np.float32)
    vp0_tr_np = vp0[tr_mask].astype(np.float32)
    w0_tr_np = w0[tr_mask].astype(np.float32)

    X0_va_np = ((X0[val_mask] - mean) * inv_s).astype(np.float32)
    X1_va_np = ((X1[val_mask] - mean) * inv_s).astype(np.float32)
    y0_va_np = y0[val_mask].astype(np.float32)
    w0_va_np = w0[val_mask].astype(np.float32)
    hi_va = w0_va_np > 1.25
    if not hi_va.any():
        hi_va = np.ones(len(w0_va_np), dtype=bool)

    keep_on_gpu = device.type == "cuda" and len(X0_tr_np) <= 3_000_000
    X0_tr_t = _to_training_device(X0_tr_np, device, keep_on_gpu)
    X1_tr_t = _to_training_device(X1_tr_np, device, keep_on_gpu)
    y0_tr_t = _to_training_device(y0_tr_np, device, keep_on_gpu)
    vp0_tr_t = _to_training_device(vp0_tr_np, device, keep_on_gpu)
    w0_tr_t = _to_training_device(w0_tr_np, device, keep_on_gpu)
    tp_tr_t = None
    if teacher_anti_logits is not None:
        tp_np = (1.0 / (1.0 + np.exp(-np.clip(teacher_anti_logits[tr_mask], -30.0, 30.0)))).astype(np.float32)
        tp_tr_t = _to_training_device(tp_np, device, keep_on_gpu)

    X0_va_t = torch.from_numpy(X0_va_np).to(device)
    X1_va_t = torch.from_numpy(X1_va_np).to(device)
    y0_va_t = torch.from_numpy(y0_va_np).to(device)
    hi_va_t = torch.from_numpy(hi_va).to(device)

    model = ResNnueMLP(in_dim=IN_DIM, h1=h1, h2=h2, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    n_tr = len(X0_tr_np)
    best_score = 1e9
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device if keep_on_gpu else torch.device("cpu"))
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            x0b = X0_tr_t[idx] if keep_on_gpu else X0_tr_t[idx].to(device, non_blocking=True)
            x1b = X1_tr_t[idx] if keep_on_gpu else X1_tr_t[idx].to(device, non_blocking=True)
            yb = y0_tr_t[idx] if keep_on_gpu else y0_tr_t[idx].to(device, non_blocking=True)
            vpb = vp0_tr_t[idx] if keep_on_gpu else vp0_tr_t[idx].to(device, non_blocking=True)
            wb = w0_tr_t[idx] if keep_on_gpu else w0_tr_t[idx].to(device, non_blocking=True)

            l0, v0 = model(x0b)
            l1, v1 = model(x1b)
            anti_logit = 0.5 * (l0 - l1)
            anti_vp = 0.5 * (v0 - v1)
            bce_hard = F.binary_cross_entropy_with_logits(anti_logit, yb, reduction="none")
            if tp_tr_t is not None:
                tpb = tp_tr_t[idx] if keep_on_gpu else tp_tr_t[idx].to(device, non_blocking=True)
                bce_soft = F.binary_cross_entropy_with_logits(anti_logit, tpb, reduction="none")
                bce = (1.0 - distill_alpha) * bce_hard + distill_alpha * bce_soft
            else:
                bce = bce_hard
            hub = F.smooth_l1_loss(anti_vp, vpb, beta=0.25, reduction="none")
            loss = ((bce + 0.50 * hub) * wb).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logit = 0.5 * (model.forward_win_logit(X0_va_t) - model.forward_win_logit(X1_va_t))
            va_bce_all = float(F.binary_cross_entropy_with_logits(va_logit, y0_va_t).item())
            va_bce_hi = float(F.binary_cross_entropy_with_logits(va_logit[hi_va_t], y0_va_t[hi_va_t]).item())
            score = 0.4 * va_bce_all + 0.6 * va_bce_hi
            if score < best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (1, max(2, epochs // 2), epochs):
            va_prob = torch.sigmoid(va_logit).detach().cpu().numpy()
            va_auc_all = roc_auc_fast(y0_va_np, va_prob)
            va_auc_hi = roc_auc_fast(y0_va_np[hi_va], va_prob[hi_va])
            print(
                f"  [{tag} {h1}x{h2} s{seed} f{val_mod}] ep {ep:2d}/{epochs}: "
                f"bce={va_bce_all:.4f} (auc={va_auc_all:.4f}) | hi_bce={va_bce_hi:.4f} (auc={va_auc_hi:.4f}) "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        va_logit_t = 0.5 * (model.forward_win_logit(X0_va_t) - model.forward_win_logit(X1_va_t))
        va_bce_all = float(F.binary_cross_entropy_with_logits(va_logit_t, y0_va_t).item())
        va_bce_hi = float(F.binary_cross_entropy_with_logits(va_logit_t[hi_va_t], y0_va_t[hi_va_t]).item())
        va_logit_np = va_logit_t.detach().cpu().numpy()
        va_prob = 1.0 / (1.0 + np.exp(-np.clip(va_logit_np, -30.0, 30.0)))
        va_auc_all = roc_auc_fast(y0_va_np, va_prob)
        va_auc_hi = roc_auc_fast(y0_va_np[hi_va], va_prob[hi_va])

    exported = export_folded_nnue(model, mean, raw_std)
    rn = load_rn_single(exported)
    X0_va_raw, X1_va_raw = X0[val_mask], X1[val_mask]
    n_chk = min(64, len(X0_va_raw))
    max_err = max(
        abs(
            float(va_logit_np[i])
            - 0.5
            * (
                float(rn.eval_features(X0_va_raw[i].tolist()))
                - float(rn.eval_features(X1_va_raw[i].tolist()))
            )
        )
        for i in range(n_chk)
    )
    print(
        f"  [{tag} {h1}x{h2} s{seed} parity] max |py-rust|={max_err:.2e} | "
        f"best bce={va_bce_all:.4f} auc={va_auc_all:.4f} hi_auc={va_auc_hi:.4f}",
        flush=True,
    )
    assert max_err < 1e-3, f"PyTorch/Rust parity failure: {max_err}"

    return (
        exported,
        {
            "h1": h1,
            "h2": h2,
            "seed": seed,
            "val_mod": val_mod,
            "val_bce_all": va_bce_all,
            "val_auc_all": va_auc_all,
            "val_bce_hi": va_bce_hi,
            "val_auc_hi": va_auc_hi,
            "parity_err": max_err,
        },
        va_logit_np,
        y0_va_np,
    )


def run_weight_sweep(
    label_prefix: str,
    mid_p: list[float],
    open_p: list[float],
    cand_mid: list[catan_rs.RustNnue],
    cand_open: list[catan_rs.RustNnue],
    opp_mid: list[catan_rs.RustNnue],
    opp_open: list[catan_rs.RustNnue],
    opp_mid_w: tuple[float, float],
    opp_open_w: tuple[float, float],
    num_pairs: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grid = [
        (1.0, 18.0, 0.5, 20.0),
        (1.0, 24.0, 0.25, 22.0),
        (0.6, 20.0, 0.0, 20.0),
        (0.4, 22.0, 0.0, 24.0),
    ]
    rows = []
    for sw, nw, osw, onw in grid:
        lbl = f"{label_prefix} mid({sw},{nw})+open({osw},{onw})"
        r = catan_rs.eval_hybrid_vs_hybrid(
            mid_p,
            mid_p,
            cand_open_params=open_p,
            opp_open_params=open_p,
            cand_mid_nnue=cand_mid,
            cand_open_nnue=cand_open,
            opp_mid_nnue=opp_mid,
            opp_open_nnue=opp_open,
            cand_spsa_w=sw,
            cand_nnue_w=nw,
            cand_open_spsa_w=osw,
            cand_open_nnue_w=onw,
            opp_spsa_w=opp_mid_w[0],
            opp_nnue_w=opp_mid_w[1],
            opp_open_spsa_w=opp_open_w[0],
            opp_open_nnue_w=opp_open_w[1],
            num_pairs=num_pairs,
            seed=seed,
            beam_width=10,
            max_depth=4,
        )
        elo = elo_from_wr(r["win_rate"])
        print(
            f"  {lbl:44s} | {r['wins']:4d}/{r['games']} ({r['win_rate']*100:5.2f}%) "
            f"| {elo:+6.1f} Elo | vp={r['vp_diff']:+.2f} | sweeps {r['pairs_w']}-{r['pairs_l']} | {r['elapsed_sec']:.1f}s",
            flush=True,
        )
        rows.append({"label": lbl, "sw": sw, "nw": nw, "osw": osw, "onw": onw, **r, "elo": elo})
    best = max(rows, key=lambda x: (x["win_rate"], x["vp_diff"]))
    return best, rows


def run_holdout(
    label: str,
    mid_p: list[float],
    open_p: list[float],
    opp_mid_p: list[float],
    opp_open_p: list[float],
    cand_mid: list[catan_rs.RustNnue],
    cand_open: list[catan_rs.RustNnue],
    opp_mid: list[catan_rs.RustNnue] | None,
    opp_open: list[catan_rs.RustNnue] | None,
    cand_w: tuple[float, float, float, float],
    opp_w: tuple[float, float, float, float],
    num_pairs: int,
    seed: int,
) -> dict[str, Any]:
    r = catan_rs.eval_hybrid_vs_hybrid(
        mid_p,
        opp_mid_p,
        cand_open_params=open_p,
        opp_open_params=opp_open_p,
        cand_mid_nnue=cand_mid,
        cand_open_nnue=cand_open,
        opp_mid_nnue=opp_mid,
        opp_open_nnue=opp_open,
        cand_spsa_w=cand_w[0],
        cand_nnue_w=cand_w[1],
        cand_open_spsa_w=cand_w[2],
        cand_open_nnue_w=cand_w[3],
        opp_spsa_w=opp_w[0],
        opp_nnue_w=opp_w[1],
        opp_open_spsa_w=opp_w[2],
        opp_open_nnue_w=opp_w[3],
        num_pairs=num_pairs,
        seed=seed,
        beam_width=10,
        max_depth=4,
    )
    elo = elo_from_wr(r["win_rate"])
    print(
        f"  [Holdout] {label:40s} | {r['wins']:4d}/{r['games']} ({r['win_rate']*100:5.2f}%) "
        f"| {elo:+6.1f} Elo | vp={r['vp_diff']:+.2f} | sweeps {r['pairs_w']}-{r['pairs_l']} | {r['elapsed_sec']:.1f}s",
        flush=True,
    )
    return {"label": label, "cand_w": list(cand_w), **r, "elo": elo}


def train_or_load_ensemble(
    out_dir: Path,
    prefix: str,
    kind: str,
    specs: list[tuple[int, int, int, int]],
    X: np.ndarray,
    yw: np.ndarray,
    yv: np.ndarray,
    w: np.ndarray,
    gids: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cfgs, metrics = [], []
    for h1, h2, seed, val_mod in specs:
        p = out_dir / f"{prefix}_{kind}_{h1}x{h2}_s{seed}_f{val_mod}.json"
        mp = out_dir / f"{prefix}_{kind}_{h1}x{h2}_s{seed}_f{val_mod}.metrics.json"
        if p.exists() and mp.exists():
            cfgs.append(json.loads(p.read_text(encoding="utf-8")))
            metrics.append(json.loads(mp.read_text(encoding="utf-8")))
            print(f"  [{prefix}-{kind}] loaded cached {p.name}", flush=True)
            continue
        if kind == "mid":
            cfg, met, _, _ = train_mid_model(
                X, yw, yv, w, gids,
                h1=h1, h2=h2, seed=seed, device=device,
                epochs=epochs, batch_size=batch_size, val_mod=val_mod,
                tag=f"{prefix}-Mid",
            )
        else:
            cfg, met, _, _ = train_open_model(
                X, yw, yv, w, gids,
                h1=h1, h2=h2, seed=seed, device=device,
                epochs=epochs, batch_size=batch_size, val_mod=val_mod,
                tag=f"{prefix}-Open",
            )
        p.write_text(json.dumps(cfg), encoding="utf-8")
        mp.write_text(json.dumps(met, indent=2), encoding="utf-8")
        cfgs.append(cfg)
        metrics.append(met)

    ens_path = out_dir / f"{prefix}_{kind}_ens{len(cfgs)}.json"
    ens_path.write_text(json.dumps({"models": cfgs}), encoding="utf-8")
    return cfgs, metrics


def save_summary(out_dir: Path, summary: dict[str, Any]) -> None:
    tmp = out_dir / "run74_summary.tmp.json"
    dst = out_dir / "run74_summary.json"
    tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp.replace(dst)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run 74: Gen-4 -> Gen-5 Rust NNUE + Distillation")
    ap.add_argument("--preset", choices=["smoke", "gen4", "fast_full", "full"], default="fast_full")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs" / "74-rust-nnue-gen5")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--gen4-fast-mid-games", type=int, default=None)
    ap.add_argument("--gen4-ens-mid-games", type=int, default=None)
    ap.add_argument("--gen4-fast-open-games", type=int, default=None)
    ap.add_argument("--gen4-ens-open-games", type=int, default=None)
    ap.add_argument("--gen5-mid-games", type=int, default=None)
    ap.add_argument("--gen5-open-games", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=None)
    ap.add_argument("--sweep-pairs", type=int, default=None)
    ap.add_argument("--holdout-pairs", type=int, default=None)
    ap.add_argument("--epochs-mid", type=int, default=None)
    ap.add_argument("--epochs-open", type=int, default=None)
    ap.add_argument("--skip-gen5", action="store_true")
    ap.add_argument("--skip-distill", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    presets = {
        "smoke": dict(
            g4_fast_mid=20, g4_ens_mid=20, g4_fast_open=20, g4_ens_open=20,
            g5_mid=40, g5_open=40,
            shard_size=20, sweep_pairs=10, holdout_pairs=12,
            epochs_mid=2, epochs_open=2, n_ens=2,
        ),
        "gen4": dict(
            g4_fast_mid=60000, g4_ens_mid=15000, g4_fast_open=50000, g4_ens_open=12000,
            g5_mid=0, g5_open=0,
            shard_size=10000, sweep_pairs=1000, holdout_pairs=2000,
            epochs_mid=24, epochs_open=30, n_ens=5,
        ),
        # ~3.3h (~$3) on 12-vCPU RTX 4090: 147k pure >=2120 Elo midgame + 120k RCT opening!
        "fast_full": dict(
            g4_fast_mid=60000, g4_ens_mid=12000, g4_fast_open=50000, g4_ens_open=10000,
            g5_mid=75000, g5_open=60000,
            shard_size=10000, sweep_pairs=1000, holdout_pairs=2000,
            epochs_mid=24, epochs_open=30, n_ens=5,
        ),
        "full": dict(
            g4_fast_mid=100000, g4_ens_mid=30000, g4_fast_open=80000, g4_ens_open=25000,
            g5_mid=120000, g5_open=100000,
            shard_size=15000, sweep_pairs=1000, holdout_pairs=2000,
            epochs_mid=24, epochs_open=30, n_ens=5,
        ),
    }
    cfg_p = presets[args.preset]
    g4_fast_mid = args.gen4_fast_mid_games if args.gen4_fast_mid_games is not None else cfg_p["g4_fast_mid"]
    g4_ens_mid = args.gen4_ens_mid_games if args.gen4_ens_mid_games is not None else cfg_p["g4_ens_mid"]
    g4_fast_open = args.gen4_fast_open_games if args.gen4_fast_open_games is not None else cfg_p["g4_fast_open"]
    g4_ens_open = args.gen4_ens_open_games if args.gen4_ens_open_games is not None else cfg_p["g4_ens_open"]
    gen5_mid_games = args.gen5_mid_games if args.gen5_mid_games is not None else cfg_p["g5_mid"]
    gen5_open_games = args.gen5_open_games if args.gen5_open_games is not None else cfg_p["g5_open"]
    shard_size = args.shard_size if args.shard_size is not None else cfg_p["shard_size"]
    sweep_pairs = args.sweep_pairs if args.sweep_pairs is not None else cfg_p["sweep_pairs"]
    holdout_pairs = args.holdout_pairs if args.holdout_pairs is not None else cfg_p["holdout_pairs"]
    epochs_mid = args.epochs_mid if args.epochs_mid is not None else cfg_p["epochs_mid"]
    epochs_open = args.epochs_open if args.epochs_open is not None else cfg_p["epochs_open"]
    n_ens = cfg_p["n_ens"]

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    out_dir: Path = args.out_dir
    shards_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Run 74 ({args.preset}) | device={device} "
        f"{'(' + torch.cuda.get_device_name(0) + ')' if device.type == 'cuda' else ''} "
        f"| cpus={os.cpu_count()} | RAYON={os.environ.get('RAYON_NUM_THREADS', 'auto')} | out={out_dir} ===",
        flush=True,
    )

    spsa = json.loads((PLAYERS_DIR / "spsa_leaf_params_v1.json").read_text(encoding="utf-8"))
    mid_p, open_p = spsa["mid_params"], spsa["open_params"]
    def_p = catan_rs.default_leaf_params()

    rn_v2_mid = load_rn_list_from_json(PLAYERS_DIR / "nnue_mid_v2_ens5.json")
    rn_v2_open = load_rn_list_from_json(PLAYERS_DIR / "nnue_open_v2_ens5.json")
    rn_v1_mid = load_rn_list_from_json(PLAYERS_DIR / "nnue_mid_v1.json")
    rn_v1_open = load_rn_list_from_json(PLAYERS_DIR / "nnue_open_v1.json")

    summary: dict[str, Any] = {
        "preset": args.preset,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "cpu_count": os.cpu_count(),
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS"),
        "config": {
            "g4_fast_mid_games": g4_fast_mid,
            "g4_ens_mid_games": g4_ens_mid,
            "g4_fast_open_games": g4_fast_open,
            "g4_ens_open_games": g4_ens_open,
            "gen5_mid_games": gen5_mid_games,
            "gen5_open_games": gen5_open_games,
            "shard_size": shard_size,
            "sweep_pairs": sweep_pairs,
            "holdout_pairs": holdout_pairs,
            "epochs_mid": epochs_mid,
            "epochs_open": epochs_open,
        },
    }
    save_summary(out_dir, summary)

    # ------------------------------------------------------------------
    # PHASE 1: Gen-4 Pure On-Policy RN-v2 (Fast Single + Full Ens5)
    # ------------------------------------------------------------------
    print("\n=== PHASE 1: Gen-4 Pure On-Policy RN-v2 Collection & Training ===", flush=True)
    m4_parts, o4_parts = [], []
    if g4_fast_mid > 0:
        X_fm, yw_fm, yv_fm, g_fm = collect_mid_sharded(
            shards_dir, "g4_rnv2single_mid", g4_fast_mid, shard_size,
            base_seed=7400001, gid_offset=0,
            mid_p=mid_p, open_p=open_p,
            mid_nnue=rn_v2_mid[0], open_nnue=rn_v2_open[0],
            spsa_w=RN_V2_MID_W[0], nnue_w=RN_V2_MID_W[1],
            open_spsa_w=RN_V2_OPEN_W[0], open_nnue_w=RN_V2_OPEN_W[1],
        )
        m4_parts.append((X_fm, yw_fm, yv_fm, np.ones(len(X_fm), dtype=np.float32), g_fm))
    if g4_ens_mid > 0:
        X_em, yw_em, yv_em, g_em = collect_mid_sharded(
            shards_dir, "g4_rnv2ens5_mid", g4_ens_mid, min(shard_size, 4000),
            base_seed=7420001, gid_offset=2_000_000,
            mid_p=mid_p, open_p=open_p,
            mid_nnue=rn_v2_mid, open_nnue=rn_v2_open,
            spsa_w=RN_V2_MID_W[0], nnue_w=RN_V2_MID_W[1],
            open_spsa_w=RN_V2_OPEN_W[0], open_nnue_w=RN_V2_OPEN_W[1],
        )
        m4_parts.append((X_em, yw_em, yv_em, np.full(len(X_em), 2.5, dtype=np.float32), g_em))

    X_m4 = np.concatenate([p[0] for p in m4_parts], axis=0)
    yw_m4 = np.concatenate([p[1] for p in m4_parts], axis=0)
    yv_m4 = np.concatenate([p[2] for p in m4_parts], axis=0)
    w_m4 = np.concatenate([p[3] for p in m4_parts], axis=0)
    g_m4 = np.concatenate([p[4] for p in m4_parts], axis=0)

    if g4_fast_open > 0:
        X_fo, yw_fo, yv_fo, g_fo = collect_open_sharded(
            shards_dir, "g4_rnv2single_open", g4_fast_open, shard_size,
            base_seed=7410001, gid_offset=0,
            mid_p=mid_p, open_p=open_p,
            mid_nnue=rn_v2_mid[0], spsa_w=RN_V2_MID_W[0], nnue_w=RN_V2_MID_W[1],
        )
        o4_parts.append((X_fo, yw_fo, yv_fo, np.ones(len(X_fo), dtype=np.float32), g_fo))
    if g4_ens_open > 0:
        X_eo, yw_eo, yv_eo, g_eo = collect_open_sharded(
            shards_dir, "g4_rnv2ens5_open", g4_ens_open, min(shard_size, 4000),
            base_seed=7430001, gid_offset=2_000_000,
            mid_p=mid_p, open_p=open_p,
            mid_nnue=rn_v2_mid, spsa_w=RN_V2_MID_W[0], nnue_w=RN_V2_MID_W[1],
        )
        o4_parts.append((X_eo, yw_eo, yv_eo, np.full(len(X_eo), 2.5, dtype=np.float32), g_eo))

    X_o4 = np.concatenate([p[0] for p in o4_parts], axis=0)
    yw_o4 = np.concatenate([p[1] for p in o4_parts], axis=0)
    yv_o4 = np.concatenate([p[2] for p in o4_parts], axis=0)
    w_o4 = np.concatenate([p[3] for p in o4_parts], axis=0)
    g_o4 = np.concatenate([p[4] for p in o4_parts], axis=0)

    mid4_specs = [
        (256, 128, 741, 0),
        (256, 96, 742, 1),
        (224, 128, 743, 2),
        (192, 128, 744, 3),
        (256, 112, 745, 4),
    ][:n_ens]
    open4_specs = [
        (256, 96, 841, 0),
        (256, 64, 842, 1),
        (192, 96, 843, 2),
        (224, 96, 844, 3),
        (192, 128, 845, 4),
    ][:n_ens]

    bs_mid = 8192 if device.type == "cuda" else 4096
    bs_open = 4096 if device.type == "cuda" else 2048

    mid4_cfgs, mid4_metrics = train_or_load_ensemble(
        out_dir, "gen4", "mid", mid4_specs, X_m4, yw_m4, yv_m4, w_m4, g_m4,
        device=device, epochs=epochs_mid, batch_size=bs_mid,
    )
    open4_cfgs, open4_metrics = train_or_load_ensemble(
        out_dir, "gen4", "open", open4_specs, X_o4, yw_o4, yv_o4, w_o4, g_o4,
        device=device, epochs=epochs_open, batch_size=bs_open,
    )
    rn_g4_mid = [load_rn_single(c) for c in mid4_cfgs]
    rn_g4_open = [load_rn_single(c) for c in open4_cfgs]

    # Distill Gen-4 Ens5 -> fast Gen-4 single net for 4x faster Gen-5 on-policy generation!
    print("\n--- Distilling Gen-4 Ensemble -> Fast Gen-4 Single Generator ---", flush=True)
    g4_dm_path = out_dir / "gen4_mid_distill_single.json"
    g4_do_path = out_dir / "gen4_open_distill_single.json"
    if g4_dm_path.exists():
        g4_dist_mid_cfg = json.loads(g4_dm_path.read_text(encoding="utf-8"))
    else:
        t_m4 = rust_nnue_eval_batch(mid4_cfgs, X_m4, device=device)
        g4_dist_mid_cfg, _, _, _ = train_mid_model(
            X_m4, yw_m4, yv_m4, w_m4, g_m4,
            h1=256, h2=128, seed=749, device=device,
            epochs=epochs_mid + 2, batch_size=bs_mid,
            dropout=0.04, weight_decay=5e-4, val_mod=0,
            tag="Gen4-Distill-Mid", teacher_logits=t_m4, distill_alpha=0.55,
        )
        g4_dm_path.write_text(json.dumps(g4_dist_mid_cfg), encoding="utf-8")

    if g4_do_path.exists():
        g4_dist_open_cfg = json.loads(g4_do_path.read_text(encoding="utf-8"))
    else:
        t_o40 = rust_nnue_eval_batch(open4_cfgs, X_o4[0::2], device=device)
        t_o41 = rust_nnue_eval_batch(open4_cfgs, X_o4[1::2], device=device)
        g4_dist_open_cfg, _, _, _ = train_open_model(
            X_o4, yw_o4, yv_o4, w_o4, g_o4,
            h1=256, h2=96, seed=849, device=device,
            epochs=epochs_open + 2, batch_size=bs_open,
            dropout=0.08, weight_decay=1e-3, val_mod=0,
            tag="Gen4-Distill-Open", teacher_anti_logits=0.5 * (t_o40 - t_o41), distill_alpha=0.55,
        )
        g4_do_path.write_text(json.dumps(g4_dist_open_cfg), encoding="utf-8")

    rn_g4_dist_mid = load_rn_single(g4_dist_mid_cfg)
    rn_g4_dist_open = load_rn_single(g4_dist_open_cfg)

    print("\n--- Gen-4 Weight Sweep vs RN-v2 ---", flush=True)
    best_g4, sweep_g4 = run_weight_sweep(
        f"Gen4-Ens{n_ens}", mid_p, open_p, rn_g4_mid, rn_g4_open,
        rn_v2_mid, rn_v2_open, RN_V2_MID_W, RN_V2_OPEN_W,
        num_pairs=sweep_pairs, seed=2100001,
    )
    g4_w = (best_g4["sw"], best_g4["nw"], best_g4["osw"], best_g4["onw"])
    ho_g4_v2 = run_holdout(
        f"Gen4-Ens{n_ens} vs RN-v2", mid_p, open_p, mid_p, open_p,
        rn_g4_mid, rn_g4_open, rn_v2_mid, rn_v2_open,
        g4_w, (*RN_V2_MID_W, *RN_V2_OPEN_W),
        num_pairs=holdout_pairs, seed=2200001,
    )
    ho_g4dist_v2 = run_holdout(
        "Gen4-Distill-Single vs RN-v2", mid_p, open_p, mid_p, open_p,
        [rn_g4_dist_mid], [rn_g4_dist_open], rn_v2_mid, rn_v2_open,
        g4_w, (*RN_V2_MID_W, *RN_V2_OPEN_W),
        num_pairs=min(holdout_pairs, 1000), seed=2250001,
    )

    summary["gen4"] = {
        "mid_rows": int(len(X_m4)),
        "open_games": int(len(X_o4) // 2),
        "mid_metrics": mid4_metrics,
        "open_metrics": open4_metrics,
        "sweep_vs_rn_v2": sweep_g4,
        "best_weights": list(g4_w),
        "holdout_vs_rn_v2": ho_g4_v2,
        "holdout_distill_vs_rn_v2": ho_g4dist_v2,
    }
    save_summary(out_dir, summary)

    if args.skip_gen5 or gen5_mid_games <= 0:
        print("\nSkipping Gen-5 as requested. Done!", flush=True)
        return

    # ------------------------------------------------------------------
    # PHASE 2: Gen-5 Pure On-Policy Gen-4-Distill Collection & Pooled Training
    # ------------------------------------------------------------------
    print("\n=== PHASE 2: Gen-5 Pure On-Policy Gen-4-Distill Collection & Pooled Training ===", flush=True)
    X_m5, yw_m5, yv_m5, g_m5 = collect_mid_sharded(
        shards_dir, "g5_g4dist_mid", gen5_mid_games, shard_size,
        base_seed=7500001, gid_offset=10_000_000,
        mid_p=mid_p, open_p=open_p,
        mid_nnue=rn_g4_dist_mid, open_nnue=rn_g4_dist_open,
        spsa_w=g4_w[0], nnue_w=g4_w[1],
        open_spsa_w=g4_w[2], open_nnue_w=g4_w[3],
    )
    X_o5, yw_o5, yv_o5, g_o5 = collect_open_sharded(
        shards_dir, "g5_g4dist_open", gen5_open_games, shard_size,
        base_seed=7510001, gid_offset=10_000_000,
        mid_p=mid_p, open_p=open_p,
        mid_nnue=rn_g4_dist_mid, spsa_w=g4_w[0], nnue_w=g4_w[1],
    )

    X_m_pool = np.concatenate([X_m4, X_m5], axis=0)
    yw_m_pool = np.concatenate([yw_m4, yw_m5], axis=0)
    yv_m_pool = np.concatenate([yv_m4, yv_m5], axis=0)
    w_m_pool = np.concatenate([
        w_m4,
        np.full(len(X_m5), 2.5, dtype=np.float32),
    ])
    g_m_pool = np.concatenate([g_m4, g_m5], axis=0)

    X_o_pool = np.concatenate([X_o4, X_o5], axis=0)
    yw_o_pool = np.concatenate([yw_o4, yw_o5], axis=0)
    yv_o_pool = np.concatenate([yv_o4, yv_o5], axis=0)
    w_o_pool = np.concatenate([
        w_o4,
        np.full(len(X_o5), 2.5, dtype=np.float32),
    ])
    g_o_pool = np.concatenate([g_o4, g_o5], axis=0)

    print(
        f"Pooled pure >=2140-Elo dataset: Mid={len(X_m_pool):,} rows, Open={len(X_o_pool)//2:,} games",
        flush=True,
    )

    mid5_specs = [
        (256, 128, 751, 0),
        (256, 128, 752, 1),
        (256, 96, 753, 2),
        (224, 128, 754, 3),
        (256, 112, 755, 4),
    ][:n_ens]
    open5_specs = [
        (256, 96, 851, 0),
        (256, 96, 852, 1),
        (224, 96, 853, 2),
        (192, 128, 854, 3),
        (256, 64, 855, 4),
    ][:n_ens]

    mid5_cfgs, mid5_metrics = train_or_load_ensemble(
        out_dir, "gen5", "mid", mid5_specs, X_m_pool, yw_m_pool, yv_m_pool, w_m_pool, g_m_pool,
        device=device, epochs=epochs_mid, batch_size=bs_mid,
    )
    open5_cfgs, open5_metrics = train_or_load_ensemble(
        out_dir, "gen5", "open", open5_specs, X_o_pool, yw_o_pool, yv_o_pool, w_o_pool, g_o_pool,
        device=device, epochs=epochs_open, batch_size=bs_open,
    )
    rn_g5_mid = [load_rn_single(c) for c in mid5_cfgs]
    rn_g5_open = [load_rn_single(c) for c in open5_cfgs]

    print("\n--- Gen-5 Weight Sweep vs RN-v2 ---", flush=True)
    best_g5, sweep_g5 = run_weight_sweep(
        f"Gen5-Ens{n_ens}", mid_p, open_p, rn_g5_mid, rn_g5_open,
        rn_v2_mid, rn_v2_open, RN_V2_MID_W, RN_V2_OPEN_W,
        num_pairs=sweep_pairs, seed=2300001,
    )
    g5_w = (best_g5["sw"], best_g5["nw"], best_g5["osw"], best_g5["onw"])

    print("\n--- Gen-5 Untouched Rust Holdouts ---", flush=True)
    ho_g5_v2 = run_holdout(
        f"Gen5-Ens{n_ens} vs RN-v2", mid_p, open_p, mid_p, open_p,
        rn_g5_mid, rn_g5_open, rn_v2_mid, rn_v2_open,
        g5_w, (*RN_V2_MID_W, *RN_V2_OPEN_W),
        num_pairs=holdout_pairs, seed=2400001,
    )
    ho_g5_v1 = run_holdout(
        f"Gen5-Ens{n_ens} vs RN-v1", mid_p, open_p, mid_p, open_p,
        rn_g5_mid, rn_g5_open, rn_v1_mid, rn_v1_open,
        g5_w, (*RN_V1_MID_W, *RN_V1_OPEN_W),
        num_pairs=holdout_pairs, seed=2500001,
    )
    ho_g5_pv2 = run_holdout(
        f"Gen5-Ens{n_ens} vs Rust P V2", mid_p, open_p, def_p, def_p,
        rn_g5_mid, rn_g5_open, None, None,
        g5_w, (1.0, 0.0, 1.0, 0.0),
        num_pairs=holdout_pairs, seed=2600001,
    )

    summary["gen5"] = {
        "mid_rows_pooled": int(len(X_m_pool)),
        "open_games_pooled": int(len(X_o_pool) // 2),
        "mid_metrics": mid5_metrics,
        "open_metrics": open5_metrics,
        "sweep_vs_rn_v2": sweep_g5,
        "best_weights": list(g5_w),
        "holdout_vs_rn_v2": ho_g5_v2,
        "holdout_vs_rn_v1": ho_g5_v1,
        "holdout_vs_pv2": ho_g5_pv2,
    }
    save_summary(out_dir, summary)

    # ------------------------------------------------------------------
    # PHASE 3: Distill Gen-5 Ens5 -> Fast Single Net (~1.5-2 ms/decision)
    # ------------------------------------------------------------------
    if args.skip_distill:
        print("\nSkipping distillation as requested. Done!", flush=True)
        return

    print("\n=== PHASE 3: Distilling Gen-5 Ensemble -> Fast Single Net ===", flush=True)
    dm_path = out_dir / "gen5_mid_distill_single.json"
    do_path = out_dir / "gen5_open_distill_single.json"

    if dm_path.exists():
        distill_mid_cfg = json.loads(dm_path.read_text(encoding="utf-8"))
        distill_mid_met = {"cached": True}
    else:
        t_mid_logits = rust_nnue_eval_batch(mid5_cfgs, X_m_pool, device=device)
        distill_mid_cfg, distill_mid_met, _, _ = train_mid_model(
            X_m_pool, yw_m_pool, yv_m_pool, w_m_pool, g_m_pool,
            h1=256, h2=128, seed=799, device=device,
            epochs=epochs_mid + 4, batch_size=bs_mid,
            dropout=0.04, weight_decay=5e-4, val_mod=0,
            tag="Distill-Mid", teacher_logits=t_mid_logits, distill_alpha=0.55,
        )
        dm_path.write_text(json.dumps(distill_mid_cfg), encoding="utf-8")

    if do_path.exists():
        distill_open_cfg = json.loads(do_path.read_text(encoding="utf-8"))
        distill_open_met = {"cached": True}
    else:
        t_o0 = rust_nnue_eval_batch(open5_cfgs, X_o_pool[0::2], device=device)
        t_o1 = rust_nnue_eval_batch(open5_cfgs, X_o_pool[1::2], device=device)
        t_open_anti = 0.5 * (t_o0 - t_o1)
        distill_open_cfg, distill_open_met, _, _ = train_open_model(
            X_o_pool, yw_o_pool, yv_o_pool, w_o_pool, g_o_pool,
            h1=256, h2=96, seed=899, device=device,
            epochs=epochs_open + 4, batch_size=bs_open,
            dropout=0.08, weight_decay=1e-3, val_mod=0,
            tag="Distill-Open", teacher_anti_logits=t_open_anti, distill_alpha=0.55,
        )
        do_path.write_text(json.dumps(distill_open_cfg), encoding="utf-8")

    rn_dist_mid = [load_rn_single(distill_mid_cfg)]
    rn_dist_open = [load_rn_single(distill_open_cfg)]

    ho_dist_v2 = run_holdout(
        "Gen5-Distill-Single vs RN-v2", mid_p, open_p, mid_p, open_p,
        rn_dist_mid, rn_dist_open, rn_v2_mid, rn_v2_open,
        g5_w, (*RN_V2_MID_W, *RN_V2_OPEN_W),
        num_pairs=holdout_pairs, seed=2700001,
    )
    ho_dist_g5 = run_holdout(
        f"Gen5-Distill-Single vs Gen5-Ens{n_ens}", mid_p, open_p, mid_p, open_p,
        rn_dist_mid, rn_dist_open, rn_g5_mid, rn_g5_open,
        g5_w, g5_w,
        num_pairs=holdout_pairs, seed=2800001,
    )

    summary["distill_single"] = {
        "mid_metrics": distill_mid_met,
        "open_metrics": distill_open_met,
        "holdout_vs_rn_v2": ho_dist_v2,
        "holdout_vs_gen5_ens": ho_dist_g5,
    }
    save_summary(out_dir, summary)
    print(f"\nALL DONE! Summary saved to {out_dir / 'run74_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

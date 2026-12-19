"""Run 75: 176-Feature v3 + Stockfish SCReLU + Multi-Task Aux + Pure On-Policy Gen-6 Rust NNUE.

Phases (resumable shard-by-shard on /workspace):
1. Collect 176-feature Gen-6 self-play midgame games (with v_search + 4 aux targets)
   and mixed on-policy/RCT opening games using Run 74 Gen-5 generators.
2. Controlled GPU Architecture & Target Ablations (all on exact same Gen-6 dataset):
   - A0: 132-feat ReLU 256x128 (legacy baseline on Gen-6 data)
   - A1: 176-feat ReLU 256x128 (pure +44 v3 feature gain)
   - A2: 176-feat SCReLU 384x192 (Stockfish SCReLU + wider net)
   - A3: 176-feat SCReLU 384x192 + 4 Aux heads (LR, LA, turns_left, my_final_vp)
   - A4: 176-feat SCReLU 384x192 + Aux + Search-blended target (0.85 win + 0.15 sig(v_search))
   - A5: 176-feat SCReLU 512x192 + Aux (extra-wide)
   Plus Opening ablations: O0 (132 ReLU 256x96) vs O1 (176 ReLU 256x96) vs O2 (176 SCReLU 384x128).
   Each candidate is benchmarked in a 2,000-game mirrored Rust match vs Run 74 Gen5-Ens5!
3. Train full 5-model diverse CV-fold Ensemble (Ens5) of the winning Mid + Open recipes,
   sweep hybrid blend weights (including pure zero-SPSA NNUE), distill into a fast single
   generator, and run untouched 4,000-game mirrored holdouts vs Gen5-Ens5, RN-v2, RN-v1, P V2.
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

IN_DIM_V2 = 132
IN_DIM_V3 = 176
REPO_ROOT = Path(__file__).resolve().parents[2]
PLAYERS_DIR = REPO_ROOT / "catanatron" / "catanatron" / "players"

RN_V2_MID_W = (1.0, 18.0)
RN_V2_OPEN_W = (0.5, 20.0)
RN_V1_MID_W = (1.0, 12.0)
RN_V1_OPEN_W = (1.0, 15.0)
GEN5_MID_W = (0.6, 20.0)
GEN5_OPEN_W = (0.0, 20.0)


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


def apply_act(x: torch.Tensor, activation: int) -> torch.Tensor:
    if activation == 1:
        return x.clamp(0.0, 1.0).square()
    return F.relu(x)


class ResNnueMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = IN_DIM_V3,
        h1: int = 384,
        h2: int = 192,
        dropout: float = 0.06,
        activation: int = 1,
        use_aux: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2
        self.activation = int(activation)
        self.use_aux = bool(use_aux)
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3_win = nn.Linear(h2, 1)
        self.fc3_vp = nn.Linear(h2, 1)
        self.fc3_aux = nn.Linear(h2, 4) if use_aux else None
        self.skip_win = nn.Linear(in_dim, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        if self.activation == 1:
            nn.init.constant_(self.fc1.bias, 0.15)
            nn.init.constant_(self.fc2.bias, 0.15)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        a1 = self.drop(apply_act(self.fc1(x), self.activation))
        a2 = self.drop(apply_act(self.fc2(a1), self.activation))
        logit = (self.fc3_win(a2) + self.skip_win(x)).squeeze(-1)
        vp = self.fc3_vp(a2).squeeze(-1)
        aux = self.fc3_aux(a2) if self.fc3_aux is not None else None
        return logit, vp, aux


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
        "activation": int(model.activation),
        "w1": w1_f.astype(np.float32).reshape(-1).tolist(),
        "b1": b1_f.astype(np.float32).tolist(),
        "w2": w2.astype(np.float32).reshape(-1).tolist(),
        "b2": b2.astype(np.float32).tolist(),
        "w3": w3.astype(np.float32).tolist(),
        "b3": float(np.float32(b3_f)),
        "w_skip": w_skip_f.astype(np.float32).tolist(),
    }


def load_rn_single(cfg: dict[str, Any]) -> catan_rs.RustNnue:
    act = cfg.get("activation", 0)
    if isinstance(act, str):
        act = 1 if act.lower() == "screlu" else 0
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
        int(act),
    )


def load_rn_list_from_json(path: Path) -> list[catan_rs.RustNnue]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "models" in payload:
        return [load_rn_single(m) for m in payload["models"]]
    return [load_rn_single(payload)]


def rust_nnue_eval_batch(
    cfgs: list[dict[str, Any]], X: np.ndarray, device: torch.device, batch_size: int = 32768
) -> np.ndarray:
    """Evaluate folded NNUE ensemble logits on GPU/CPU in batches (exact match to Rust)."""
    out = np.zeros(len(X), dtype=np.float32)
    models_t = []
    for cfg in cfgs:
        h1, h2 = int(cfg["h1"]), int(cfg["h2"])
        in_dim = int(cfg.get("in_dim", len(cfg["w1"]) // h1))
        act = int(cfg.get("activation", 0))
        w1 = torch.tensor(cfg["w1"], dtype=torch.float32, device=device).view(h1, in_dim)
        b1 = torch.tensor(cfg["b1"], dtype=torch.float32, device=device)
        w2 = torch.tensor(cfg["w2"], dtype=torch.float32, device=device).view(h2, h1)
        b2 = torch.tensor(cfg["b2"], dtype=torch.float32, device=device)
        w3 = torch.tensor(cfg["w3"], dtype=torch.float32, device=device)
        b3 = float(cfg["b3"])
        ws = torch.tensor(cfg["w_skip"], dtype=torch.float32, device=device) if cfg.get("w_skip") else None
        models_t.append((in_dim, act, w1, b1, w2, b2, w3, b3, ws))

    inv_n = 1.0 / len(models_t)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb_full = torch.from_numpy(X[start : start + batch_size]).to(device, non_blocking=True)
            acc = torch.zeros(xb_full.shape[0], dtype=torch.float32, device=device)
            for in_dim, act, w1, b1, w2, b2, w3, b3, ws in models_t:
                xb = xb_full[:, :in_dim]
                a1 = apply_act(F.linear(xb, w1, b1), act)
                a2 = apply_act(F.linear(a1, w2, b2), act)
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
    mid_nnue: list[catan_rs.RustNnue],
    open_nnue: list[catan_rs.RustNnue],
    spsa_w: float,
    nnue_w: float,
    open_spsa_w: float,
    open_nnue_w: float,
    beam_width: int = 10,
    max_depth: int = 4,
    open_eps: float = 0.18,
    mid_eps: float = 0.12,
    samples_per_game: int = 12,
    tactics_kw: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / shard_size))
    xs, yws, yvs, vss, auxs, gids = [], [], [], [], [], []
    done_games = 0
    t_all = time.time()
    tkw = tactics_kw or {}

    for s_idx in range(n_shards):
        g_this = min(shard_size, total_games - done_games)
        if g_this <= 0:
            break
        shard_path = shards_dir / f"{tag}_s{s_idx:03d}_n{g_this}.npz"
        if shard_path.exists():
            d = np.load(shard_path)
            X = d["X"]
            yw = d["yw"]
            yv = d["yv"]
            vs = d["vs"]
            aux = d["aux"]
            g = d["g"]
            print(f"  [{tag}] loaded cached shard {s_idx+1}/{n_shards}: {len(yw):,} rows ({shard_path.name})", flush=True)
        else:
            res = catan_rs.collect_selfplay_data(
                mid_p,
                open_p,
                mid_nnue,
                open_nnue,
                spsa_w,
                nnue_w,
                open_spsa_w,
                open_nnue_w,
                num_games=g_this,
                seed=base_seed + done_games * 131,
                beam_width=beam_width,
                max_depth=max_depth,
                open_eps=open_eps,
                mid_eps=mid_eps,
                samples_per_game=samples_per_game,
                **tkw,
            )
            nf = int(res["num_features"])
            X = np.frombuffer(res["features_bytes"], dtype="<f4").reshape(-1, nf).copy()
            yw = np.frombuffer(res["y_win_bytes"], dtype="<f4").copy()
            yv = np.frombuffer(res["y_vp_diff_bytes"], dtype="<f4").copy()
            vs = np.frombuffer(res["v_search_bytes"], dtype="<f4").copy()
            aux = np.frombuffer(res["y_aux_bytes"], dtype="<f4").reshape(-1, 4).copy()
            g = np.frombuffer(res["game_ids_bytes"], dtype="<u4").copy() + np.uint32(gid_offset + done_games)
            np.savez(shard_path, X=X, yw=yw, yv=yv, vs=vs, aux=aux, g=g)
            gps = g_this / max(res["elapsed_sec"], 1e-6)
            rem = total_games - (done_games + g_this)
            eta_m = (rem / max(gps, 1e-6)) / 60.0
            print(
                f"  [{tag}] shard {s_idx+1}/{n_shards}: {len(yw):,} rows in {res['elapsed_sec']:.1f}s "
                f"({gps:.1f} g/s) | total {done_games+g_this:,}/{total_games:,} | ETA {eta_m:.1f}m",
                flush=True,
            )
        xs.append(X)
        yws.append(yw)
        yvs.append(yv)
        vss.append(vs)
        auxs.append(aux)
        gids.append(g)
        done_games += g_this

    X_all = np.concatenate(xs, axis=0)
    yw_all = np.concatenate(yws, axis=0)
    yv_all = np.concatenate(yvs, axis=0)
    vs_all = np.concatenate(vss, axis=0)
    aux_all = np.concatenate(auxs, axis=0)
    g_all = np.concatenate(gids, axis=0)
    print(f"  [{tag}] READY: {len(yw_all):,} rows from {total_games:,} games ({time.time()-t_all:.1f}s wall)", flush=True)
    return X_all, yw_all, yv_all, vs_all, aux_all, g_all


def collect_open_sharded(
    shards_dir: Path,
    tag: str,
    total_games: int,
    shard_size: int,
    base_seed: int,
    gid_offset: int,
    mid_p: list[float],
    open_p: list[float],
    mid_nnue: list[catan_rs.RustNnue],
    open_nnue: list[catan_rs.RustNnue],
    spsa_w: float,
    nnue_w: float,
    open_spsa_w: float,
    open_nnue_w: float,
    beam_width: int = 10,
    max_depth: int = 4,
    top_k_open: int = 10,
    onpolicy_prob: float = 0.45,
    tactics_kw: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / shard_size))
    x0s, x1s, yws, yvs, gids = [], [], [], [], []
    done_games = 0
    t_all = time.time()
    tkw = tactics_kw or {}

    for s_idx in range(n_shards):
        g_this = min(shard_size, total_games - done_games)
        if g_this <= 0:
            break
        shard_path = shards_dir / f"{tag}_s{s_idx:03d}_n{g_this}.npz"
        if shard_path.exists():
            d = np.load(shard_path)
            X0, X1, yw, yv, g = d["X0"], d["X1"], d["yw"], d["yv"], d["g"]
            print(f"  [{tag}] loaded cached shard {s_idx+1}/{n_shards}: {len(yw):,} games ({shard_path.name})", flush=True)
        else:
            res = catan_rs.collect_opening_rct_data(
                mid_p,
                open_p,
                mid_nnue,
                spsa_w,
                nnue_w,
                num_games=g_this,
                seed=base_seed + done_games * 137,
                beam_width=beam_width,
                max_depth=max_depth,
                top_k_open=top_k_open,
                open_nnue=open_nnue,
                open_spsa_weight=open_spsa_w,
                open_nnue_weight=open_nnue_w,
                onpolicy_prob=onpolicy_prob,
                **tkw,
            )
            nf = int(res["num_features"])
            X = np.frombuffer(res["features_bytes"], dtype="<f4").reshape(-1, nf)
            yw_raw = np.frombuffer(res["y_win_bytes"], dtype="<f4")
            yv_raw = np.frombuffer(res["y_vp_diff_bytes"], dtype="<f4")
            g_raw = np.frombuffer(res["game_ids_bytes"], dtype="<u4")
            X0 = X[0::2].copy()
            X1 = X[1::2].copy()
            yw = yw_raw[0::2].copy()
            yv = yv_raw[0::2].copy()
            g = g_raw[0::2].copy() + np.uint32(gid_offset + done_games)
            np.savez(shard_path, X0=X0, X1=X1, yw=yw, yv=yv, g=g)
            gps = g_this / max(res["elapsed_sec"], 1e-6)
            rem = total_games - (done_games + g_this)
            eta_m = (rem / max(gps, 1e-6)) / 60.0
            print(
                f"  [{tag}] shard {s_idx+1}/{n_shards}: {len(yw):,} games in {res['elapsed_sec']:.1f}s "
                f"({gps:.1f} g/s) | total {done_games+g_this:,}/{total_games:,} | ETA {eta_m:.1f}m",
                flush=True,
            )
        x0s.append(X0)
        x1s.append(X1)
        yws.append(yw)
        yvs.append(yv)
        gids.append(g)
        done_games += g_this

    X0_all = np.concatenate(x0s, axis=0)
    X1_all = np.concatenate(x1s, axis=0)
    yw_all = np.concatenate(yws, axis=0)
    yv_all = np.concatenate(yvs, axis=0)
    g_all = np.concatenate(gids, axis=0)
    print(f"  [{tag}] READY: {len(yw_all):,} paired opening games ({time.time()-t_all:.1f}s wall)", flush=True)
    return X0_all, X1_all, yw_all, yv_all, g_all


def train_mid_nnue_gpu(
    X_full: np.ndarray,
    yw: np.ndarray,
    yv: np.ndarray,
    gids: np.ndarray,
    sample_w: np.ndarray,
    device: torch.device,
    *,
    in_dim: int = IN_DIM_V3,
    h1: int = 384,
    h2: int = 192,
    activation: int = 1,
    use_aux: bool = True,
    y_aux: np.ndarray | None = None,
    v_search: np.ndarray | None = None,
    search_blend: float = 0.0,
    seed: int = 751,
    val_mod: int = 0,
    epochs: int = 24,
    batch_size: int = 8192,
    lr: float = 2.2e-3,
    dropout: float = 0.06,
    soft_logits: np.ndarray | None = None,
    distill_alpha: float = 0.0,
    tag: str = "Mid",
) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X = X_full[:, :in_dim]
    val_mask = (gids % 5) == val_mod
    tr_mask = ~val_mask

    mean = X[tr_mask].mean(axis=0).astype(np.float32)
    raw_std = X[tr_mask].std(axis=0).astype(np.float32)
    inv_std = np.where(raw_std < 1e-3, 0.0, 1.0 / np.maximum(raw_std, 1e-3)).astype(np.float32)

    X_tr = torch.from_numpy(((X[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_tr = torch.from_numpy(yw[tr_mask].astype(np.float32)).to(device)
    yv_tr = torch.from_numpy(yv[tr_mask].astype(np.float32)).to(device)
    sw_tr = torch.from_numpy(sample_w[tr_mask].astype(np.float32)).to(device)
    aux_tr = torch.from_numpy(y_aux[tr_mask].astype(np.float32)).to(device) if (use_aux and y_aux is not None) else None

    if soft_logits is not None and distill_alpha > 0.0:
        soft_tr = torch.sigmoid(torch.from_numpy(soft_logits[tr_mask].astype(np.float32)).to(device))
        target_tr = (1.0 - distill_alpha) * yw_tr + distill_alpha * soft_tr
    elif v_search is not None and search_blend > 0.0:
        vs_prob = torch.sigmoid(torch.from_numpy(v_search[tr_mask].astype(np.float32)).to(device))
        target_tr = (1.0 - search_blend) * yw_tr + search_blend * vs_prob
    else:
        target_tr = yw_tr

    X_va = torch.from_numpy(((X[val_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_va_np = yw[val_mask].astype(np.float32)
    sw_va_np = sample_w[val_mask].astype(np.float32)
    yw_va = torch.from_numpy(yw_va_np).to(device)

    model = ResNnueMLP(in_dim, h1, h2, dropout=dropout, activation=activation, use_aux=(aux_tr is not None)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)

    n_tr = X_tr.shape[0]
    best_bce = 1e9
    best_auc = 0.0
    best_hi_bce = 1e9
    best_hi_auc = 0.0
    best_state = None
    hi_mask = sw_va_np >= (float(sw_va_np.max()) - 1e-6)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            yb = target_tr[idx]
            yvb = yv_tr[idx]
            wb = sw_tr[idx]
            logit, vp_p, aux_p = model(xb)
            l_bce = F.binary_cross_entropy_with_logits(logit, yb, reduction="none")
            l_vp = F.huber_loss(vp_p, yvb, delta=0.25, reduction="none")
            loss_vec = l_bce + 0.45 * l_vp
            if aux_p is not None and aux_tr is not None:
                ab = aux_tr[idx]
                l_lr = F.binary_cross_entropy_with_logits(aux_p[:, 0], ab[:, 0], reduction="none")
                l_la = F.binary_cross_entropy_with_logits(aux_p[:, 1], ab[:, 1], reduction="none")
                l_tl = F.huber_loss(aux_p[:, 2], ab[:, 2], delta=0.2, reduction="none")
                l_fv = F.huber_loss(aux_p[:, 3], ab[:, 3], delta=0.2, reduction="none")
                loss_vec = loss_vec + 0.06 * (l_lr + l_la) + 0.15 * (l_tl + l_fv)
            loss = (wb * loss_vec).sum() / wb.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits = []
            for start in range(0, X_va.shape[0], 32768):
                vl, _, _ = model(X_va[start : start + 32768])
                va_logits.append(vl)
            va_l = torch.cat(va_logits, dim=0)
            va_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
            va_np = va_l.cpu().numpy()
            va_auc = roc_auc_fast(yw_va_np, va_np)
            if hi_mask.any():
                hi_t = torch.from_numpy(hi_mask).to(device)
                hi_bce = float(F.binary_cross_entropy_with_logits(va_l[hi_t], yw_va[hi_t]).item())
                hi_auc = roc_auc_fast(yw_va_np[hi_mask], va_np[hi_mask])
            else:
                hi_bce, hi_auc = va_bce, va_auc

        if va_bce < best_bce:
            best_bce = va_bce
            best_auc = va_auc
            best_hi_bce = hi_bce
            best_hi_auc = hi_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs // 2, epochs):
            print(
                f"  [{tag} {in_dim}d {'SC' if activation==1 else 'Re'} {h1}x{h2} s{seed} f{val_mod}] "
                f"ep {ep:2d}/{epochs}: bce={va_bce:.4f} (auc={va_auc:.4f}) | hi_bce={hi_bce:.4f} (auc={hi_auc:.4f}) ({time.time()-t0:.1f}s)",
                flush=True,
            )

    model.load_state_dict(best_state)
    cfg = export_folded_nnue(model, mean, raw_std)
    rn = load_rn_single(cfg)
    raw_va_sample = X[val_mask][:256]
    with torch.no_grad():
        py_l, _, _ = model(X_va[:256])
        py_l = py_l.cpu().numpy()
    rs_l = np.array([rn.eval_features(row.tolist()) for row in raw_va_sample], dtype=np.float32)
    parity_err = float(np.max(np.abs(py_l - rs_l)))
    assert parity_err < 1e-4, f"Parity mismatch: {parity_err}"
    print(f"  [{tag} s{seed} parity] max |py-rust|={parity_err:.2e} | best bce={best_bce:.4f} auc={best_auc:.4f} hi_auc={best_hi_auc:.4f}", flush=True)
    return cfg, {
        "in_dim": in_dim,
        "h1": h1,
        "h2": h2,
        "activation": activation,
        "use_aux": use_aux,
        "search_blend": search_blend,
        "seed": seed,
        "val_mod": val_mod,
        "val_bce_all": best_bce,
        "val_auc_all": best_auc,
        "val_bce_hi": best_hi_bce,
        "val_auc_hi": best_hi_auc,
        "parity_err": parity_err,
    }


def train_open_nnue_gpu(
    X0_full: np.ndarray,
    X1_full: np.ndarray,
    yw: np.ndarray,
    yv: np.ndarray,
    gids: np.ndarray,
    sample_w: np.ndarray,
    device: torch.device,
    *,
    in_dim: int = IN_DIM_V3,
    h1: int = 384,
    h2: int = 128,
    activation: int = 1,
    seed: int = 851,
    val_mod: int = 0,
    epochs: int = 32,
    batch_size: int = 4096,
    lr: float = 2.0e-3,
    dropout: float = 0.08,
    soft_logits: np.ndarray | None = None,
    distill_alpha: float = 0.0,
    tag: str = "Open",
) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X0 = X0_full[:, :in_dim]
    X1 = X1_full[:, :in_dim]
    val_mask = (gids % 5) == val_mod
    tr_mask = ~val_mask

    X_tr_both = np.concatenate([X0[tr_mask], X1[tr_mask]], axis=0)
    mean = X_tr_both.mean(axis=0).astype(np.float32)
    raw_std = X_tr_both.std(axis=0).astype(np.float32)
    inv_std = np.where(raw_std < 1e-3, 0.0, 1.0 / np.maximum(raw_std, 1e-3)).astype(np.float32)

    X0_tr = torch.from_numpy(((X0[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
    X1_tr = torch.from_numpy(((X1[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_tr = torch.from_numpy(yw[tr_mask].astype(np.float32)).to(device)
    yv_tr = torch.from_numpy(yv[tr_mask].astype(np.float32)).to(device)
    sw_tr = torch.from_numpy(sample_w[tr_mask].astype(np.float32)).to(device)

    if soft_logits is not None and distill_alpha > 0.0:
        soft_tr = torch.sigmoid(torch.from_numpy(soft_logits[tr_mask].astype(np.float32)).to(device))
        target_tr = (1.0 - distill_alpha) * yw_tr + distill_alpha * soft_tr
    else:
        target_tr = yw_tr

    X0_va = torch.from_numpy(((X0[val_mask] - mean) * inv_std).astype(np.float32)).to(device)
    X1_va = torch.from_numpy(((X1[val_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_va_np = yw[val_mask].astype(np.float32)
    sw_va_np = sample_w[val_mask].astype(np.float32)
    yw_va = torch.from_numpy(yw_va_np).to(device)

    model = ResNnueMLP(in_dim, h1, h2, dropout=dropout, activation=activation, use_aux=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n_tr = X0_tr.shape[0]
    best_bce = 1e9
    best_auc = 0.0
    best_hi_bce = 1e9
    best_hi_auc = 0.0
    best_state = None
    hi_mask = sw_va_np >= (float(sw_va_np.max()) - 1e-6)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            l0, vp0, _ = model(X0_tr[idx])
            l1, vp1, _ = model(X1_tr[idx])
            logit = 0.5 * (l0 - l1)
            vp_diff = 0.5 * (vp0 - vp1)
            wb = sw_tr[idx]
            l_bce = F.binary_cross_entropy_with_logits(logit, target_tr[idx], reduction="none")
            l_vp = F.huber_loss(vp_diff, yv_tr[idx], delta=0.25, reduction="none")
            loss = (wb * (l_bce + 0.5 * l_vp)).sum() / wb.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            l0, _, _ = model(X0_va)
            l1, _, _ = model(X1_va)
            va_l = 0.5 * (l0 - l1)
            va_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
            va_np = va_l.cpu().numpy()
            va_auc = roc_auc_fast(yw_va_np, va_np)
            if hi_mask.any():
                hi_t = torch.from_numpy(hi_mask).to(device)
                hi_bce = float(F.binary_cross_entropy_with_logits(va_l[hi_t], yw_va[hi_t]).item())
                hi_auc = roc_auc_fast(yw_va_np[hi_mask], va_np[hi_mask])
            else:
                hi_bce, hi_auc = va_bce, va_auc

        if va_bce < best_bce:
            best_bce = va_bce
            best_auc = va_auc
            best_hi_bce = hi_bce
            best_hi_auc = hi_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs // 2, epochs):
            print(
                f"  [{tag} {in_dim}d {'SC' if activation==1 else 'Re'} {h1}x{h2} s{seed} f{val_mod}] "
                f"ep {ep:2d}/{epochs}: bce={va_bce:.4f} (auc={va_auc:.4f}) | hi_bce={hi_bce:.4f} (auc={hi_auc:.4f}) ({time.time()-t0:.1f}s)",
                flush=True,
            )

    model.load_state_dict(best_state)
    cfg = export_folded_nnue(model, mean, raw_std)
    rn = load_rn_single(cfg)
    raw0 = X0[val_mask][:128]
    raw1 = X1[val_mask][:128]
    with torch.no_grad():
        l0, _, _ = model(X0_va[:128])
        l1, _, _ = model(X1_va[:128])
        py_l = (0.5 * (l0 - l1)).cpu().numpy()
    rs_l = np.array(
        [0.5 * (rn.eval_features(r0.tolist()) - rn.eval_features(r1.tolist())) for r0, r1 in zip(raw0, raw1)],
        dtype=np.float32,
    )
    parity_err = float(np.max(np.abs(py_l - rs_l)))
    assert parity_err < 1e-4, f"Opening parity mismatch: {parity_err}"
    print(f"  [{tag} s{seed} parity] max |py-rust|={parity_err:.2e} | best bce={best_bce:.4f} auc={best_auc:.4f}", flush=True)
    return cfg, {
        "in_dim": in_dim,
        "h1": h1,
        "h2": h2,
        "activation": activation,
        "seed": seed,
        "val_mod": val_mod,
        "val_bce_all": best_bce,
        "val_auc_all": best_auc,
        "val_bce_hi": best_hi_bce,
        "val_auc_hi": best_hi_auc,
        "parity_err": parity_err,
    }


def eval_match(
    label: str,
    mid_p: list[float],
    open_p: list[float],
    cand_mid: list[catan_rs.RustNnue],
    cand_open: list[catan_rs.RustNnue],
    cand_w: tuple[float, float, float, float],
    opp_mid: list[catan_rs.RustNnue] | None,
    opp_open: list[catan_rs.RustNnue] | None,
    opp_w: tuple[float, float, float, float],
    num_pairs: int,
    seed: int,
    opp_params: list[float] | None = None,
    opp_open_params: list[float] | None = None,
    extra_kw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    r = catan_rs.eval_hybrid_vs_hybrid(
        mid_p,
        opp_params if opp_params is not None else mid_p,
        open_p,
        opp_open_params if opp_open_params is not None else open_p,
        cand_mid,
        cand_open,
        opp_mid,
        opp_open,
        cand_w[0],
        cand_w[1],
        cand_w[2],
        cand_w[3],
        opp_w[0],
        opp_w[1],
        opp_w[2],
        opp_w[3],
        num_pairs=num_pairs,
        seed=seed,
        beam_width=10,
        max_depth=4,
        **(extra_kw or {}),
    )
    elo = elo_from_wr(r["win_rate"])
    print(
        f"  {label:46s} | {r['wins']:4d}/{r['games']} ({100*r['win_rate']:5.2f}%) | "
        f"{elo:+6.1f} Elo | vp={r['vp_diff']:+5.2f} | sweeps {r['pairs_w']}-{r['pairs_l']} | {r['elapsed_sec']:.1f}s",
        flush=True,
    )
    return {"label": label, "cand_w": list(cand_w), **r, "elo": elo}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["smoke", "full"], default="full")
    ap.add_argument("--out-dir", type=str, default="/workspace/runs/75-rust-nnue-v3-gen6")
    ap.add_argument("--gen5-dir", type=str, default="/workspace/runs/74-rust-nnue-gen5")
    ap.add_argument("--smart-tactics", action="store_true")
    ap.add_argument("--nnue-discard", action="store_true")
    ap.add_argument("--steal-bonus", type=float, default=1.35)
    ap.add_argument("--preroll-knight-thresh", type=float, default=0.8)
    ap.add_argument("--opening-k-extra", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    gen5_dir = Path(args.gen5_dir)
    if not (gen5_dir / "gen5_mid_ens5.json").exists():
        gen5_dir = REPO_ROOT / "runs" / "74-rust-nnue-gen5"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"=== Run 75 ({args.preset}) | device={device} ({gpu_name}) | cpus={os.cpu_count()} "
        f"| RAYON={os.environ.get('RAYON_NUM_THREADS', 'auto')} | out={out_dir} ===",
        flush=True,
    )

    if args.preset == "smoke":
        cfg_s = dict(
            g6_single_mid=1000, g6_ens_mid=400, g6_single_open=800, g6_ens_open=400,
            shard_size=500, abl_pairs=100, sweep_pairs=100, holdout_pairs=200,
            epochs_mid=6, epochs_open=8,
        )
    else:
        cfg_s = dict(
            g6_single_mid=120000, g6_ens_mid=30000, g6_single_open=80000, g6_ens_open=20000,
            shard_size=15000, abl_pairs=1000, sweep_pairs=1000, holdout_pairs=2000,
            epochs_mid=24, epochs_open=30,
        )

    spsa_payload = json.loads((PLAYERS_DIR / "spsa_leaf_params_v1.json").read_text(encoding="utf-8"))
    mid_p = [float(x) for x in spsa_payload["mid_params"]]
    open_p = [float(x) for x in spsa_payload["open_params"]]
    default_p = list(catan_rs.default_leaf_params())

    g5_single_mid = load_rn_list_from_json(gen5_dir / "gen5_mid_distill_single.json")
    g5_single_open = load_rn_list_from_json(gen5_dir / "gen5_open_distill_single.json")
    g5_ens_mid = load_rn_list_from_json(gen5_dir / "gen5_mid_ens5.json")
    g5_ens_open = load_rn_list_from_json(gen5_dir / "gen5_open_ens5.json")
    rnv2_mid = load_rn_list_from_json(PLAYERS_DIR / "nnue_mid_v2_ens5.json")
    rnv2_open = load_rn_list_from_json(PLAYERS_DIR / "nnue_open_v2_ens5.json")
    rnv1_mid = load_rn_list_from_json(PLAYERS_DIR / "nnue_mid_v1.json")
    rnv1_open = load_rn_list_from_json(PLAYERS_DIR / "nnue_open_v1.json")

    tkw_collect = dict(
        use_nnue_discard=args.nnue_discard,
        use_smart_tactics=args.smart_tactics,
        steal_bonus=args.steal_bonus,
        preroll_knight_thresh=args.preroll_knight_thresh,
        opening_k_extra=args.opening_k_extra,
    )
    tkw_cand = dict(
        cand_nnue_discard=args.nnue_discard,
        cand_smart_tactics=args.smart_tactics,
        cand_steal_bonus=args.steal_bonus,
        cand_preroll_knight_thresh=args.preroll_knight_thresh,
        cand_opening_k_extra=args.opening_k_extra,
    )

    summary: dict[str, Any] = {
        "preset": args.preset,
        "device": str(device),
        "gpu_name": gpu_name,
        "cpu_count": os.cpu_count(),
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "auto"),
        "config": cfg_s,
        "tactics": tkw_collect,
    }

    # =========================================================================
    # PHASE 1: Collect 176-feature Gen-6 Pure On-Policy Mid + Mixed Open Data
    # =========================================================================
    print("\n=== PHASE 1: Gen-6 176-Feature Pure On-Policy Collection ===", flush=True)
    X_s, yw_s, yv_s, vs_s, aux_s, g_s = collect_mid_sharded(
        shards_dir, "g6_g5single_mid", cfg_s["g6_single_mid"], cfg_s["shard_size"],
        base_seed=75_000_001, gid_offset=0,
        mid_p=mid_p, open_p=open_p, mid_nnue=g5_single_mid, open_nnue=g5_single_open,
        spsa_w=GEN5_MID_W[0], nnue_w=GEN5_MID_W[1], open_spsa_w=GEN5_OPEN_W[0], open_nnue_w=GEN5_OPEN_W[1],
        tactics_kw=tkw_collect,
    )
    X_e, yw_e, yv_e, vs_e, aux_e, g_e = collect_mid_sharded(
        shards_dir, "g6_g5ens5_mid", cfg_s["g6_ens_mid"], max(500, cfg_s["shard_size"] // 3),
        base_seed=75_500_001, gid_offset=200_000,
        mid_p=mid_p, open_p=open_p, mid_nnue=g5_ens_mid, open_nnue=g5_ens_open,
        spsa_w=GEN5_MID_W[0], nnue_w=GEN5_MID_W[1], open_spsa_w=GEN5_OPEN_W[0], open_nnue_w=GEN5_OPEN_W[1],
        tactics_kw=tkw_collect,
    )
    X_mid = np.concatenate([X_s, X_e], axis=0)
    yw_mid = np.concatenate([yw_s, yw_e], axis=0)
    yv_mid = np.concatenate([yv_s, yv_e], axis=0)
    vs_mid = np.concatenate([vs_s, vs_e], axis=0)
    aux_mid = np.concatenate([aux_s, aux_e], axis=0)
    g_mid = np.concatenate([g_s, g_e], axis=0)
    sw_mid = np.concatenate([
        np.ones(len(yw_s), dtype=np.float32),
        np.full(len(yw_e), 2.5, dtype=np.float32),
    ])

    X0_s, X1_s, oyw_s, oyv_s, og_s = collect_open_sharded(
        shards_dir, "g6_g5single_open", cfg_s["g6_single_open"], cfg_s["shard_size"],
        base_seed=76_000_001, gid_offset=0,
        mid_p=mid_p, open_p=open_p, mid_nnue=g5_single_mid, open_nnue=g5_single_open,
        spsa_w=GEN5_MID_W[0], nnue_w=GEN5_MID_W[1], open_spsa_w=GEN5_OPEN_W[0], open_nnue_w=GEN5_OPEN_W[1],
        top_k_open=10, onpolicy_prob=0.45, tactics_kw=tkw_collect,
    )
    X0_e, X1_e, oyw_e, oyv_e, og_e = collect_open_sharded(
        shards_dir, "g6_g5ens5_open", cfg_s["g6_ens_open"], max(500, cfg_s["shard_size"] // 3),
        base_seed=76_500_001, gid_offset=200_000,
        mid_p=mid_p, open_p=open_p, mid_nnue=g5_ens_mid, open_nnue=g5_ens_open,
        spsa_w=GEN5_MID_W[0], nnue_w=GEN5_MID_W[1], open_spsa_w=GEN5_OPEN_W[0], open_nnue_w=GEN5_OPEN_W[1],
        top_k_open=10, onpolicy_prob=0.45, tactics_kw=tkw_collect,
    )
    X0_open = np.concatenate([X0_s, X0_e], axis=0)
    X1_open = np.concatenate([X1_s, X1_e], axis=0)
    yw_open = np.concatenate([oyw_s, oyw_e], axis=0)
    yv_open = np.concatenate([oyv_s, oyv_e], axis=0)
    g_open = np.concatenate([og_s, og_e], axis=0)
    sw_open = np.concatenate([
        np.ones(len(oyw_s), dtype=np.float32),
        np.full(len(oyw_e), 2.5, dtype=np.float32),
    ])
    print(f"Gen-6 Dataset: Mid={len(yw_mid):,} rows ({X_mid.shape[1]}f), Open={len(yw_open):,} games", flush=True)

    # =========================================================================
    # PHASE 2: Controlled Architecture & Target Ablations (vs Gen5-Ens5!)
    # =========================================================================
    print("\n=== PHASE 2: Controlled Midgame & Opening Ablations ===", flush=True)
    mid_ablation_specs = [
        ("A0_132_ReLU_256x128", dict(in_dim=132, h1=256, h2=128, activation=0, use_aux=False, search_blend=0.0)),
        ("A1_176_ReLU_256x128", dict(in_dim=176, h1=256, h2=128, activation=0, use_aux=False, search_blend=0.0)),
        ("A2_176_SCReLU_384x192", dict(in_dim=176, h1=384, h2=192, activation=1, use_aux=False, search_blend=0.0)),
        ("A3_176_SCReLU_384x192_Aux", dict(in_dim=176, h1=384, h2=192, activation=1, use_aux=True, search_blend=0.0)),
        ("A4_176_SCReLU_384x192_Aux_SB15", dict(in_dim=176, h1=384, h2=192, activation=1, use_aux=True, search_blend=0.15)),
        ("A5_176_SCReLU_512x192_Aux", dict(in_dim=176, h1=512, h2=192, activation=1, use_aux=True, search_blend=0.0)),
    ]
    mid_abls = []
    for name, sp in mid_ablation_specs:
        cfg_m, met = train_mid_nnue_gpu(
            X_mid, yw_mid, yv_mid, g_mid, sw_mid, device,
            y_aux=aux_mid, v_search=vs_mid,
            seed=7500, val_mod=0, epochs=cfg_s["epochs_mid"], tag=name, **sp,
        )
        # Hold opening fixed to Gen5-Ens5 so we isolate PURE midgame value function strength!
        mres = eval_match(
            f"[Abl-Mid] {name} vs Gen5-Ens5",
            mid_p, open_p, [load_rn_single(cfg_m)], g5_ens_open,
            (0.6, 20.0, 0.0, 20.0),
            g5_ens_mid, g5_ens_open, (0.6, 20.0, 0.0, 20.0),
            num_pairs=cfg_s["abl_pairs"], seed=75_800_001,
        )
        mid_abls.append({"name": name, "spec": sp, "metrics": met, "match": mres})

    # Rank midgame recipes primarily by mirrored win_rate, tie-break by val_bce_all
    best_mid_abl = max(mid_abls, key=lambda r: (r["match"]["win_rate"], -r["metrics"]["val_bce_all"]))
    print(f"--> WINNER Midgame Ablation: {best_mid_abl['name']} (WR={100*best_mid_abl['match']['win_rate']:.2f}%, val_bce={best_mid_abl['metrics']['val_bce_all']:.4f})", flush=True)

    open_ablation_specs = [
        ("O0_132_ReLU_256x96", dict(in_dim=132, h1=256, h2=96, activation=0)),
        ("O1_176_ReLU_256x96", dict(in_dim=176, h1=256, h2=96, activation=0)),
        ("O2_176_SCReLU_384x128", dict(in_dim=176, h1=384, h2=128, activation=1)),
    ]
    open_abls = []
    for name, sp in open_ablation_specs:
        cfg_o, met = train_open_nnue_gpu(
            X0_open, X1_open, yw_open, yv_open, g_open, sw_open, device,
            seed=8500, val_mod=0, epochs=cfg_s["epochs_open"], tag=name, **sp,
        )
        # Hold midgame fixed to Gen5-Ens5 so we isolate PURE opening value function strength!
        ores = eval_match(
            f"[Abl-Open] {name} vs Gen5-Ens5",
            mid_p, open_p, g5_ens_mid, [load_rn_single(cfg_o)],
            (0.6, 20.0, 0.0, 20.0),
            g5_ens_mid, g5_ens_open, (0.6, 20.0, 0.0, 20.0),
            num_pairs=cfg_s["abl_pairs"], seed=75_850_001,
        )
        open_abls.append({"name": name, "spec": sp, "metrics": met, "match": ores})

    best_open_abl = max(open_abls, key=lambda r: (r["match"]["win_rate"], -r["metrics"]["val_bce_all"]))
    print(f"--> WINNER Opening Ablation: {best_open_abl['name']} (WR={100*best_open_abl['match']['win_rate']:.2f}%, val_bce={best_open_abl['metrics']['val_bce_all']:.4f})", flush=True)

    summary["ablations"] = {"mid": mid_abls, "open": open_abls, "best_mid": best_mid_abl["name"], "best_open": best_open_abl["name"]}

    # =========================================================================
    # PHASE 3: Full Gen-6 5-Model Diverse Ensemble + Weight Sweep + Distillation
    # =========================================================================
    print("\n=== PHASE 3: Training Full Gen-6 Ens5 with Winning Recipes ===", flush=True)
    msp = best_mid_abl["spec"]
    osp = best_open_abl["spec"]
    base_h1, base_h2 = msp["h1"], msp["h2"]
    mid_ens_shapes = [
        (base_h1, base_h2, 761, 0),
        (base_h1, max(128, base_h2 - 32), 762, 1),
        (min(512, base_h1 + 64), base_h2, 763, 2),
        (max(256, base_h1 - 64), base_h2, 764, 3),
        (base_h1, base_h2, 765, 4),
    ]
    g6_mid_cfgs, g6_mid_mets = [], []
    for h1, h2, sd, fm in mid_ens_shapes:
        cfg_m, met = train_mid_nnue_gpu(
            X_mid, yw_mid, yv_mid, g_mid, sw_mid, device,
            in_dim=msp["in_dim"], h1=h1, h2=h2, activation=msp["activation"],
            use_aux=msp["use_aux"], y_aux=aux_mid, v_search=vs_mid, search_blend=msp["search_blend"],
            seed=sd, val_mod=fm, epochs=cfg_s["epochs_mid"], tag="Gen6-Mid",
        )
        g6_mid_cfgs.append(cfg_m)
        g6_mid_mets.append(met)

    oh1, oh2 = osp["h1"], osp["h2"]
    open_ens_shapes = [
        (oh1, oh2, 861, 0),
        (oh1, max(64, oh2 - 32), 862, 1),
        (min(512, oh1 + 64), oh2, 863, 2),
        (max(192, oh1 - 64), oh2, 864, 3),
        (oh1, oh2, 865, 4),
    ]
    g6_open_cfgs, g6_open_mets = [], []
    for h1, h2, sd, fm in open_ens_shapes:
        cfg_o, met = train_open_nnue_gpu(
            X0_open, X1_open, yw_open, yv_open, g_open, sw_open, device,
            in_dim=osp["in_dim"], h1=h1, h2=h2, activation=osp["activation"],
            seed=sd, val_mod=fm, epochs=cfg_s["epochs_open"], tag="Gen6-Open",
        )
        g6_open_cfgs.append(cfg_o)
        g6_open_mets.append(met)

    (out_dir / "gen6_mid_ens5.json").write_text(json.dumps({"models": g6_mid_cfgs}), encoding="utf-8")
    (out_dir / "gen6_open_ens5.json").write_text(json.dumps({"models": g6_open_cfgs}), encoding="utf-8")
    g6_mid_rn = [load_rn_single(c) for c in g6_mid_cfgs]
    g6_open_rn = [load_rn_single(c) for c in g6_open_cfgs]

    print("\n--- Gen-6 Weight Sweep vs Gen5-Ens5 (incl. pure zero-SPSA NNUE!) ---", flush=True)
    sweep_grid = [
        (0.6, 20.0, 0.0, 20.0),
        (0.3, 22.0, 0.0, 22.0),
        (0.0, 22.0, 0.0, 22.0),
        (1.0, 22.0, 0.0, 22.0),
        (0.6, 26.0, 0.25, 22.0),
    ]
    sweep_res = []
    for sw, nw, osw, onw in sweep_grid:
        r = eval_match(
            f"Gen6-Ens5 mid({sw},{nw})+open({osw},{onw})",
            mid_p, open_p, g6_mid_rn, g6_open_rn, (sw, nw, osw, onw),
            g5_ens_mid, g5_ens_open, (0.6, 20.0, 0.0, 20.0),
            num_pairs=cfg_s["sweep_pairs"], seed=75_900_001, extra_kw=tkw_cand,
        )
        sweep_res.append({"sw": sw, "nw": nw, "osw": osw, "onw": onw, **r})
    best_sw = max(sweep_res, key=lambda r: (r["win_rate"], r["vp_diff"]))
    g6_w = (best_sw["sw"], best_sw["nw"], best_sw["osw"], best_sw["onw"])

    print("\n--- Gen-6 Untouched 4,000-Game Rust Holdouts ---", flush=True)
    ho_g5 = eval_match(
        "[Holdout] Gen6-Ens5 vs Gen5-Ens5",
        mid_p, open_p, g6_mid_rn, g6_open_rn, g6_w,
        g5_ens_mid, g5_ens_open, (0.6, 20.0, 0.0, 20.0),
        num_pairs=cfg_s["holdout_pairs"], seed=75_950_001, extra_kw=tkw_cand,
    )
    ho_v2 = eval_match(
        "[Holdout] Gen6-Ens5 vs RN-v2",
        mid_p, open_p, g6_mid_rn, g6_open_rn, g6_w,
        rnv2_mid, rnv2_open, (RN_V2_MID_W[0], RN_V2_MID_W[1], RN_V2_OPEN_W[0], RN_V2_OPEN_W[1]),
        num_pairs=cfg_s["holdout_pairs"], seed=75_960_001, extra_kw=tkw_cand,
    )
    ho_v1 = eval_match(
        "[Holdout] Gen6-Ens5 vs RN-v1",
        mid_p, open_p, g6_mid_rn, g6_open_rn, g6_w,
        rnv1_mid, rnv1_open, (RN_V1_MID_W[0], RN_V1_MID_W[1], RN_V1_OPEN_W[0], RN_V1_OPEN_W[1]),
        num_pairs=cfg_s["holdout_pairs"], seed=75_970_001, extra_kw=tkw_cand,
    )
    ho_pv2 = eval_match(
        "[Holdout] Gen6-Ens5 vs Rust P V2",
        mid_p, open_p, g6_mid_rn, g6_open_rn, g6_w,
        None, None, (1.0, 0.0, 1.0, 0.0),
        num_pairs=cfg_s["holdout_pairs"], seed=75_980_001,
        opp_params=default_p, opp_open_params=default_p, extra_kw=tkw_cand,
    )

    # =========================================================================
    # PHASE 4: Distill Gen-6 Ens5 -> Fast Single Net (for fast play & Gen-7 gen!)
    # =========================================================================
    print("\n=== PHASE 4: Distilling Gen-6 Ens5 -> Fast Single Net ===", flush=True)
    soft_mid = rust_nnue_eval_batch(g6_mid_cfgs, X_mid, device)
    dist_mid_cfg, dist_mid_met = train_mid_nnue_gpu(
        X_mid, yw_mid, yv_mid, g_mid, sw_mid, device,
        in_dim=msp["in_dim"], h1=base_h1, h2=base_h2, activation=msp["activation"],
        use_aux=msp["use_aux"], y_aux=aux_mid,
        seed=769, val_mod=0, epochs=cfg_s["epochs_mid"] + 4, dropout=0.04,
        soft_logits=soft_mid, distill_alpha=0.65, tag="Gen6-Distill-Mid",
    )
    soft_o0 = rust_nnue_eval_batch(g6_open_cfgs, X0_open, device)
    soft_o1 = rust_nnue_eval_batch(g6_open_cfgs, X1_open, device)
    dist_open_cfg, dist_open_met = train_open_nnue_gpu(
        X0_open, X1_open, yw_open, yv_open, g_open, sw_open, device,
        in_dim=osp["in_dim"], h1=oh1, h2=oh2, activation=osp["activation"],
        seed=869, val_mod=0, epochs=cfg_s["epochs_open"] + 4, dropout=0.05,
        soft_logits=0.5 * (soft_o0 - soft_o1), distill_alpha=0.65, tag="Gen6-Distill-Open",
    )
    (out_dir / "gen6_mid_distill_single.json").write_text(json.dumps(dist_mid_cfg), encoding="utf-8")
    (out_dir / "gen6_open_distill_single.json").write_text(json.dumps(dist_open_cfg), encoding="utf-8")

    ho_dist_g5 = eval_match(
        "[Holdout] Gen6-Distill-Single vs Gen5-Ens5",
        mid_p, open_p, [load_rn_single(dist_mid_cfg)], [load_rn_single(dist_open_cfg)], g6_w,
        g5_ens_mid, g5_ens_open, (0.6, 20.0, 0.0, 20.0),
        num_pairs=cfg_s["holdout_pairs"], seed=75_990_001, extra_kw=tkw_cand,
    )
    ho_dist_g6 = eval_match(
        "[Holdout] Gen6-Distill-Single vs Gen6-Ens5",
        mid_p, open_p, [load_rn_single(dist_mid_cfg)], [load_rn_single(dist_open_cfg)], g6_w,
        g6_mid_rn, g6_open_rn, g6_w,
        num_pairs=cfg_s["holdout_pairs"], seed=75_995_001, extra_kw={**tkw_cand, "opp_nnue_discard": args.nnue_discard, "opp_smart_tactics": args.smart_tactics, "opp_steal_bonus": args.steal_bonus, "opp_preroll_knight_thresh": args.preroll_knight_thresh, "opp_opening_k_extra": args.opening_k_extra},
    )

    summary["gen6"] = {
        "mid_rows": int(len(yw_mid)),
        "open_games": int(len(yw_open)),
        "mid_metrics": g6_mid_mets,
        "open_metrics": g6_open_mets,
        "sweep_vs_gen5": sweep_res,
        "best_weights": list(g6_w),
        "holdout_vs_gen5": ho_g5,
        "holdout_vs_rn_v2": ho_v2,
        "holdout_vs_rn_v1": ho_v1,
        "holdout_vs_pv2": ho_pv2,
    }
    summary["distill_single"] = {
        "mid_metrics": dist_mid_met,
        "open_metrics": dist_open_met,
        "holdout_vs_gen5": ho_dist_g5,
        "holdout_vs_gen6_ens": ho_dist_g6,
    }
    (out_dir / "run75_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Summary saved to {out_dir / 'run75_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

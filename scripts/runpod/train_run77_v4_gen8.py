"""Run 77 (Gen-8): 224-Feature v4 + Smooth 3-Stage Phase-Gated Heads + Opening Roads + Wide Ens7.

1. Collect 200k pure on-policy ~2,210-Elo midgame games (160k Gen7-Single + 40k Gen7-Ens7,
   with eval_opening_roads=True -> 2.40M 224-feature rows!) and 140k mixed on-policy/RCT
   opening games (115k Gen7-Single + 25k Gen7-Ens7, onpolicy_prob=0.55).
2. Controlled GPU Architecture Ablation on 2.40M pure 2,210-Elo rows (eval vs Gen7-Ens7):
   - V0: 176d Single-Head 512x256 + Aux + SB20 (isolates pure Gen-8 data quality)
   - V1: 224d Single-Head 512x256 + Aux + SB20 (isolates +48 v4 grandmaster features)
   - V2: 224d 3-Stage Phase-Gated 512x256 + Aux + SB20 (isolates Early/Mid/Endgame heads)
   - V3: 224d 3-Stage Phase-Gated 640x256 + Aux + SB20 (wider + phase-gated)
   - V4: 224d Single-Head 640x256 + Aux + SB20 (wider single-head)
   Plus Opening ablation: O0 (176d 384x128) vs O1 (224d 384x128) vs O2 (224d 512x128).
3. Train full 7-model diverse CV-fold Ensemble (Gen8-Ens7) with the winning Mid + Open recipes.
4. Weight sweep + Beam 16x5 + Opening Roads + Untouched 4,000-game holdouts vs Gen7-Ens7,
   Gen6-Ens5, RN-v2, and Rust P V2.
5. Super-distill Gen8-Ens7 -> fast Gen8-Distill-Single (512x256 Mid + 384x128 Open) + holdouts.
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

IN_DIM_V3 = 176
IN_DIM_V4 = 224
REPO_ROOT = Path(__file__).resolve().parents[2]
PLAYERS_DIR = REPO_ROOT / "catanatron" / "catanatron" / "players"

RN_V2_W = (1.0, 18.0, 0.5, 20.0)
GEN6_W = (0.6, 20.0, 0.0, 20.0)
GEN7_W = (0.8, 22.0, 0.0, 20.0)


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


def phase_gates_torch(max_vp_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mvp = max_vp_norm * 15.0
    g0 = torch.clamp((9.0 - mvp) * 0.2, 0.0, 1.0)
    g2 = torch.clamp((mvp - 9.0) * (1.0 / 4.5), 0.0, 1.0)
    g1 = 1.0 - g0 - g2
    return g0, g1, g2


class PhaseResNnueMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = IN_DIM_V4,
        h1: int = 512,
        h2: int = 256,
        dropout: float = 0.14,
        num_heads: int = 1,
        use_aux: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2
        self.num_heads = int(num_heads)
        self.use_aux = bool(use_aux)
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3_win = nn.Linear(h2, self.num_heads)
        self.fc3_vp = nn.Linear(h2, 1)
        self.fc3_aux = nn.Linear(h2, 4) if use_aux else None
        self.skip_win = nn.Linear(in_dim, 1, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x_norm: torch.Tensor, max_vp_norm: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        a1 = self.drop(F.relu(self.fc1(x_norm)))
        a2 = self.drop(F.relu(self.fc2(a1)))
        h = self.fc3_win(a2)
        if self.num_heads == 3:
            assert max_vp_norm is not None
            g0, g1, g2 = phase_gates_torch(max_vp_norm)
            head_out = g0 * h[:, 0] + g1 * h[:, 1] + g2 * h[:, 2]
        else:
            head_out = h.squeeze(-1)
        logit = head_out + self.skip_win(x_norm).squeeze(-1)
        vp = self.fc3_vp(a2).squeeze(-1)
        aux = self.fc3_aux(a2) if self.fc3_aux is not None else None
        return logit, vp, aux


def export_folded_v4(model: PhaseResNnueMLP, mean: np.ndarray, raw_std: np.ndarray) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        w1 = model.fc1.weight.detach().cpu().numpy().astype(np.float64)
        b1 = model.fc1.bias.detach().cpu().numpy().astype(np.float64)
        w2 = model.fc2.weight.detach().cpu().numpy().astype(np.float64)
        b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float64)
        w3 = model.fc3_win.weight.detach().cpu().numpy().astype(np.float64)  # [num_heads, h2]
        b3 = model.fc3_win.bias.detach().cpu().numpy().astype(np.float64)    # [num_heads]
        w_skip = model.skip_win.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)

    rs = raw_std.astype(np.float64)
    inv_std = np.where(rs < 1e-3, 0.0, 1.0 / np.maximum(rs, 1e-3))
    mu = mean.astype(np.float64)
    w1_f = w1 * inv_std[None, :]
    b1_f = b1 - w1_f @ mu
    w_skip_f = w_skip * inv_std
    skip_shift = float(w_skip_f @ mu)

    out: dict[str, Any] = {
        "in_dim": int(model.in_dim),
        "h1": int(model.h1),
        "h2": int(model.h2),
        "activation": 0,
        "num_heads": int(model.num_heads),
        "w1": w1_f.astype(np.float32).reshape(-1).tolist(),
        "b1": b1_f.astype(np.float32).tolist(),
        "w2": w2.astype(np.float32).reshape(-1).tolist(),
        "b2": b2.astype(np.float32).tolist(),
        "w3": w3.astype(np.float32).reshape(-1).tolist(),
        "b3": float(np.float32(b3[0] - skip_shift)),
        "w_skip": w_skip_f.astype(np.float32).tolist(),
    }
    if model.num_heads == 3:
        out["b3_phases"] = [float(np.float32(b3[k] - skip_shift)) for k in range(3)]
    return out


def load_rn_single(cfg: dict[str, Any]) -> catan_rs.RustNnue:
    act = int(cfg.get("activation", 0))
    b3_phases = [float(x) for x in cfg["b3_phases"]] if cfg.get("b3_phases") else None
    return catan_rs.RustNnue(
        int(cfg["h1"]),
        int(cfg["h2"]),
        [float(x) for x in cfg["w1"]],
        [float(x) for x in cfg["b1"]],
        [float(x) for x in cfg["w2"]],
        [float(x) for x in cfg["b2"]],
        [float(x) for x in cfg["w3"]],
        float(cfg.get("b3", 0.0)),
        [float(x) for x in cfg["w_skip"]] if cfg.get("w_skip") else None,
        act,
        b3_phases,
    )


def load_rn_list(path: Path) -> list[catan_rs.RustNnue]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "models" in payload:
        return [load_rn_single(m) for m in payload["models"]]
    return [load_rn_single(payload)]


def eval_folded_batch_gpu(
    cfgs: list[dict[str, Any]], X: np.ndarray, device: torch.device, batch_size: int = 32768
) -> np.ndarray:
    out = np.zeros(len(X), dtype=np.float32)
    models_t = []
    for cfg in cfgs:
        h1, h2 = int(cfg["h1"]), int(cfg["h2"])
        in_dim = int(cfg.get("in_dim", len(cfg["w1"]) // h1))
        nh = int(cfg.get("num_heads", 3 if cfg.get("b3_phases") else 1))
        w1 = torch.tensor(cfg["w1"], dtype=torch.float32, device=device).view(h1, in_dim)
        b1 = torch.tensor(cfg["b1"], dtype=torch.float32, device=device)
        w2 = torch.tensor(cfg["w2"], dtype=torch.float32, device=device).view(h2, h1)
        b2 = torch.tensor(cfg["b2"], dtype=torch.float32, device=device)
        w3 = torch.tensor(cfg["w3"], dtype=torch.float32, device=device).view(nh, h2)
        b3 = (
            torch.tensor(cfg["b3_phases"], dtype=torch.float32, device=device)
            if nh == 3
            else torch.tensor([float(cfg["b3"])], dtype=torch.float32, device=device)
        )
        ws = torch.tensor(cfg["w_skip"], dtype=torch.float32, device=device) if cfg.get("w_skip") else None
        models_t.append((in_dim, nh, w1, b1, w2, b2, w3, b3, ws))

    inv_n = 1.0 / len(models_t)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb_full = torch.from_numpy(X[start : start + batch_size]).to(device)
            mvp_norm = xb_full[:, 3]
            g0, g1, g2 = phase_gates_torch(mvp_norm)
            acc = torch.zeros(xb_full.shape[0], dtype=torch.float32, device=device)
            for in_dim, nh, w1, b1, w2, b2, w3, b3, ws in models_t:
                xb = xb_full[:, :in_dim]
                a1 = F.relu(F.linear(xb, w1, b1))
                a2 = F.relu(F.linear(a1, w2, b2))
                h = F.linear(a2, w3, b3)
                logit = (g0 * h[:, 0] + g1 * h[:, 1] + g2 * h[:, 2]) if nh == 3 else h.squeeze(-1)
                if ws is not None:
                    logit = logit + (xb @ ws)
                acc = acc + logit
            out[start : start + batch_size] = (acc * inv_n).cpu().numpy()
    return out


def collect_mid_sharded_v4(
    shards_dir: Path, tag: str, total_games: int, shard_size: int, base_seed: int, gid_offset: int,
    mid_p, open_p, mid_nnue, open_nnue, w: tuple[float, float, float, float],
    eval_opening_roads: bool = True,
):
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / shard_size))
    xs, yws, yvs, vss, auxs, gids = [], [], [], [], [], []
    done = 0
    t_all = time.time()
    for s_idx in range(n_shards):
        g_this = min(shard_size, total_games - done)
        if g_this <= 0:
            break
        sp = shards_dir / f"{tag}_s{s_idx:03d}_n{g_this}.npz"
        if sp.exists():
            d = np.load(sp)
            X, yw, yv, vs, aux, g = d["X"], d["yw"], d["yv"], d["vs"], d["aux"], d["g"]
            print(f"  [{tag}] cached shard {s_idx+1}/{n_shards}: {len(yw):,} rows ({sp.name})", flush=True)
        else:
            res = catan_rs.collect_selfplay_data(
                mid_p, open_p, mid_nnue, open_nnue, w[0], w[1], w[2], w[3],
                num_games=g_this, seed=base_seed + done * 131,
                beam_width=10, max_depth=4, open_eps=0.16, mid_eps=0.11, samples_per_game=12,
                eval_opening_roads=eval_opening_roads,
            )
            nf = int(res["num_features"])
            X = np.frombuffer(res["features_bytes"], dtype="<f4").reshape(-1, nf).copy()
            yw = np.frombuffer(res["y_win_bytes"], dtype="<f4").copy()
            yv = np.frombuffer(res["y_vp_diff_bytes"], dtype="<f4").copy()
            vs = np.frombuffer(res["v_search_bytes"], dtype="<f4").copy()
            aux = np.frombuffer(res["y_aux_bytes"], dtype="<f4").reshape(-1, 4).copy()
            g = np.frombuffer(res["game_ids_bytes"], dtype="<u4").copy() + np.uint32(gid_offset + done)
            np.savez(sp, X=X, yw=yw, yv=yv, vs=vs, aux=aux, g=g)
            gps = g_this / max(res["elapsed_sec"], 1e-6)
            eta = ((total_games - done - g_this) / max(gps, 1e-6)) / 60.0
            print(f"  [{tag}] shard {s_idx+1}/{n_shards}: {len(yw):,} rows in {res['elapsed_sec']:.1f}s ({gps:.1f} g/s) | total {done+g_this:,}/{total_games:,} | ETA {eta:.1f}m", flush=True)
        xs.append(X); yws.append(yw); yvs.append(yv); vss.append(vs); auxs.append(aux); gids.append(g)
        done += g_this
    print(f"  [{tag}] READY: {sum(len(a) for a in yws):,} rows ({time.time()-t_all:.1f}s wall)", flush=True)
    return (
        np.concatenate(xs, axis=0), np.concatenate(yws, axis=0), np.concatenate(yvs, axis=0),
        np.concatenate(vss, axis=0), np.concatenate(auxs, axis=0), np.concatenate(gids, axis=0),
    )


def collect_open_sharded_v4(
    shards_dir: Path, tag: str, total_games: int, shard_size: int, base_seed: int, gid_offset: int,
    mid_p, open_p, mid_nnue, open_nnue, w: tuple[float, float, float, float],
    onpolicy_prob: float = 0.55, eval_opening_roads: bool = True,
):
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / shard_size))
    x0s, x1s, yws, yvs, gids = [], [], [], [], []
    done = 0
    t_all = time.time()
    for s_idx in range(n_shards):
        g_this = min(shard_size, total_games - done)
        if g_this <= 0:
            break
        sp = shards_dir / f"{tag}_s{s_idx:03d}_n{g_this}.npz"
        if sp.exists():
            d = np.load(sp)
            X0, X1, yw, yv, g = d["X0"], d["X1"], d["yw"], d["yv"], d["g"]
            print(f"  [{tag}] cached shard {s_idx+1}/{n_shards}: {len(yw):,} games ({sp.name})", flush=True)
        else:
            res = catan_rs.collect_opening_rct_data(
                mid_p, open_p, mid_nnue, w[0], w[1],
                num_games=g_this, seed=base_seed + done * 137,
                beam_width=10, max_depth=4, top_k_open=10,
                open_nnue=open_nnue, open_spsa_weight=w[2], open_nnue_weight=w[3],
                onpolicy_prob=onpolicy_prob, eval_opening_roads=eval_opening_roads,
            )
            nf = int(res["num_features"])
            X = np.frombuffer(res["features_bytes"], dtype="<f4").reshape(-1, nf)
            yw_r = np.frombuffer(res["y_win_bytes"], dtype="<f4")
            yv_r = np.frombuffer(res["y_vp_diff_bytes"], dtype="<f4")
            g_r = np.frombuffer(res["game_ids_bytes"], dtype="<u4")
            X0, X1 = X[0::2].copy(), X[1::2].copy()
            yw, yv = yw_r[0::2].copy(), yv_r[0::2].copy()
            g = g_r[0::2].copy() + np.uint32(gid_offset + done)
            np.savez(sp, X0=X0, X1=X1, yw=yw, yv=yv, g=g)
            gps = g_this / max(res["elapsed_sec"], 1e-6)
            eta = ((total_games - done - g_this) / max(gps, 1e-6)) / 60.0
            print(f"  [{tag}] shard {s_idx+1}/{n_shards}: {len(yw):,} games in {res['elapsed_sec']:.1f}s ({gps:.1f} g/s) | total {done+g_this:,}/{total_games:,} | ETA {eta:.1f}m", flush=True)
        x0s.append(X0); x1s.append(X1); yws.append(yw); yvs.append(yv); gids.append(g)
        done += g_this
    print(f"  [{tag}] READY: {sum(len(a) for a in yws):,} opening games ({time.time()-t_all:.1f}s wall)", flush=True)
    return (
        np.concatenate(x0s, axis=0), np.concatenate(x1s, axis=0),
        np.concatenate(yws, axis=0), np.concatenate(yvs, axis=0), np.concatenate(gids, axis=0),
    )


def train_mid_v4_gpu(
    X_full, yw, yv, vs, aux, gids, sw, device,
    *, in_dim=IN_DIM_V4, h1=512, h2=256, num_heads=3, use_aux=True,
    search_blend=0.20, dropout=0.14, wd=6e-4, lr=1.5e-3,
    epochs=24, batch_size=8192, n_folds=7, val_mod=0, seed=7801,
    soft_logits=None, distill_alpha=0.0, tag="Gen8-Mid",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X = X_full[:, :in_dim]
    val_mask = (gids % n_folds) == val_mod
    tr_mask = ~val_mask

    mean = X[tr_mask].mean(axis=0).astype(np.float32)
    raw_std = X[tr_mask].std(axis=0).astype(np.float32)
    inv_std = np.where(raw_std < 1e-3, 0.0, 1.0 / np.maximum(raw_std, 1e-3)).astype(np.float32)

    X_tr = torch.from_numpy(((X[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
    mvp_tr = torch.from_numpy(X_full[tr_mask, 3].astype(np.float32)).to(device)
    yw_tr = torch.from_numpy(yw[tr_mask].astype(np.float32)).to(device)
    yv_tr = torch.from_numpy(yv[tr_mask].astype(np.float32)).to(device)
    sw_tr = torch.from_numpy(sw[tr_mask].astype(np.float32)).to(device)
    aux_tr = torch.from_numpy(aux[tr_mask].astype(np.float32)).to(device) if use_aux else None

    if soft_logits is not None and distill_alpha > 0.0:
        soft_tr = torch.sigmoid(torch.from_numpy(soft_logits[tr_mask].astype(np.float32)).to(device))
        target_tr = (1.0 - distill_alpha) * yw_tr + distill_alpha * soft_tr
    elif search_blend > 0.0:
        vs_prob = torch.sigmoid(torch.from_numpy(vs[tr_mask].astype(np.float32)).to(device))
        target_tr = (1.0 - search_blend) * yw_tr + search_blend * vs_prob
    else:
        target_tr = yw_tr

    X_va = torch.from_numpy(((X[val_mask] - mean) * inv_std).astype(np.float32)).to(device)
    mvp_va = torch.from_numpy(X_full[val_mask, 3].astype(np.float32)).to(device)
    yw_va_np = yw[val_mask].astype(np.float32)
    yw_va = torch.from_numpy(yw_va_np).to(device)

    model = PhaseResNnueMLP(in_dim, h1, h2, dropout=dropout, num_heads=num_heads, use_aux=use_aux).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n_tr = X_tr.shape[0]
    best_bce, best_auc, best_state = 1e9, 0.0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            logit, vp_p, aux_p = model(X_tr[idx], mvp_tr[idx])
            wb = sw_tr[idx]
            loss_vec = (
                F.binary_cross_entropy_with_logits(logit, target_tr[idx], reduction="none")
                + 0.45 * F.huber_loss(vp_p, yv_tr[idx], delta=0.25, reduction="none")
            )
            if aux_p is not None and aux_tr is not None:
                ab = aux_tr[idx]
                loss_vec = (
                    loss_vec
                    + 0.05 * (
                        F.binary_cross_entropy_with_logits(aux_p[:, 0], ab[:, 0], reduction="none")
                        + F.binary_cross_entropy_with_logits(aux_p[:, 1], ab[:, 1], reduction="none")
                    )
                    + 0.12 * (
                        F.huber_loss(aux_p[:, 2], ab[:, 2], delta=0.2, reduction="none")
                        + F.huber_loss(aux_p[:, 3], ab[:, 3], delta=0.2, reduction="none")
                    )
                )
            loss = (wb * loss_vec).sum() / wb.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_l = torch.cat([
                model(X_va[s : s + 32768], mvp_va[s : s + 32768])[0]
                for s in range(0, X_va.shape[0], 32768)
            ])
            va_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
            va_auc = roc_auc_fast(yw_va_np, va_l.cpu().numpy())
        if va_bce < best_bce:
            best_bce, best_auc = va_bce, va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs // 2, epochs):
            print(f"  [{tag} {in_dim}d h={num_heads} {h1}x{h2} s{seed} f{val_mod}] ep {ep:2d}/{epochs}: bce={va_bce:.4f} auc={va_auc:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    cfg = export_folded_v4(model, mean, raw_std)
    rn = load_rn_single(cfg)
    raw_va = X[val_mask][:256]
    with torch.no_grad():
        py_l = model(X_va[:256], mvp_va[:256])[0].cpu().numpy()
    rs_l = np.array([rn.eval_features(row.tolist()) for row in raw_va], dtype=np.float32)
    err = float(np.max(np.abs(py_l - rs_l)))
    assert err < 1e-4, f"Parity err: {err}"
    print(f"  [{tag} s{seed} parity] max |py-rust|={err:.2e} | best bce={best_bce:.4f} auc={best_auc:.4f}", flush=True)
    return cfg, {"in_dim": in_dim, "h1": h1, "h2": h2, "num_heads": num_heads, "seed": seed, "val_mod": val_mod, "val_bce": best_bce, "val_auc": best_auc, "parity_err": err}


def train_open_v4_gpu(
    X0_full, X1_full, yw, yv, gids, sw, device,
    *, in_dim=IN_DIM_V4, h1=384, h2=128, dropout=0.14, wd=6e-4, lr=1.6e-3,
    epochs=30, batch_size=4096, n_folds=7, val_mod=0, seed=8801,
    soft_logits=None, distill_alpha=0.0, tag="Gen8-Open",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    X0, X1 = X0_full[:, :in_dim], X1_full[:, :in_dim]
    val_mask = (gids % n_folds) == val_mod
    tr_mask = ~val_mask

    X_both = np.concatenate([X0[tr_mask], X1[tr_mask]], axis=0)
    mean = X_both.mean(axis=0).astype(np.float32)
    raw_std = X_both.std(axis=0).astype(np.float32)
    inv_std = np.where(raw_std < 1e-3, 0.0, 1.0 / np.maximum(raw_std, 1e-3)).astype(np.float32)

    X0_tr = torch.from_numpy(((X0[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
    X1_tr = torch.from_numpy(((X1[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_tr = torch.from_numpy(yw[tr_mask].astype(np.float32)).to(device)
    yv_tr = torch.from_numpy(yv[tr_mask].astype(np.float32)).to(device)
    sw_tr = torch.from_numpy(sw[tr_mask].astype(np.float32)).to(device)
    if soft_logits is not None and distill_alpha > 0.0:
        target_tr = (1.0 - distill_alpha) * yw_tr + distill_alpha * torch.sigmoid(torch.from_numpy(soft_logits[tr_mask].astype(np.float32)).to(device))
    else:
        target_tr = yw_tr

    X0_va = torch.from_numpy(((X0[val_mask] - mean) * inv_std).astype(np.float32)).to(device)
    X1_va = torch.from_numpy(((X1[val_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_va_np = yw[val_mask].astype(np.float32)
    yw_va = torch.from_numpy(yw_va_np).to(device)

    model = PhaseResNnueMLP(in_dim, h1, h2, dropout=dropout, num_heads=1, use_aux=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n_tr = X0_tr.shape[0]
    best_bce, best_auc, best_state = 1e9, 0.0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            l0, vp0, _ = model(X0_tr[idx])
            l1, vp1, _ = model(X1_tr[idx])
            wb = sw_tr[idx]
            loss_vec = (
                F.binary_cross_entropy_with_logits(0.5 * (l0 - l1), target_tr[idx], reduction="none")
                + 0.5 * F.huber_loss(0.5 * (vp0 - vp1), yv_tr[idx], delta=0.25, reduction="none")
            )
            loss = (wb * loss_vec).sum() / wb.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_l = 0.5 * (model(X0_va)[0] - model(X1_va)[0])
            va_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
            va_auc = roc_auc_fast(yw_va_np, va_l.cpu().numpy())
        if va_bce < best_bce:
            best_bce, best_auc = va_bce, va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs // 2, epochs):
            print(f"  [{tag} {in_dim}d {h1}x{h2} s{seed} f{val_mod}] ep {ep:2d}/{epochs}: bce={va_bce:.4f} auc={va_auc:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    cfg = export_folded_v4(model, mean, raw_std)
    rn = load_rn_single(cfg)
    raw0, raw1 = X0[val_mask][:128], X1[val_mask][:128]
    with torch.no_grad():
        py_l = (0.5 * (model(X0_va[:128])[0] - model(X1_va[:128])[0])).cpu().numpy()
    rs_l = np.array([0.5 * (rn.eval_features(r0.tolist()) - rn.eval_features(r1.tolist())) for r0, r1 in zip(raw0, raw1)], dtype=np.float32)
    err = float(np.max(np.abs(py_l - rs_l)))
    assert err < 1e-4, f"Open parity err: {err}"
    print(f"  [{tag} s{seed} parity] max |py-rust|={err:.2e} | best bce={best_bce:.4f} auc={best_auc:.4f}", flush=True)
    return cfg, {"in_dim": in_dim, "h1": h1, "h2": h2, "seed": seed, "val_mod": val_mod, "val_bce": best_bce, "val_auc": best_auc, "parity_err": err}


def eval_m(
    label, mid_p, open_p, cm, co, cw, om, oo, ow, num_pairs, seed,
    opp_params=None, opp_open_params=None, extra_kw=None,
):
    r = catan_rs.eval_hybrid_vs_hybrid(
        mid_p, opp_params if opp_params is not None else mid_p,
        open_p, opp_open_params if opp_open_params is not None else open_p,
        cm, co, om, oo,
        cw[0], cw[1], cw[2], cw[3], ow[0], ow[1], ow[2], ow[3],
        num_pairs=num_pairs, seed=seed, beam_width=10, max_depth=4, **(extra_kw or {}),
    )
    elo = elo_from_wr(r["win_rate"])
    print(f"  {label:48s} | {r['wins']:4d}/{r['games']} ({100*r['win_rate']:5.2f}%) | {elo:+6.1f} Elo | vp={r['vp_diff']:+5.2f} | sweeps {r['pairs_w']}-{r['pairs_l']} | {r['elapsed_sec']:.1f}s", flush=True)
    return {"label": label, "cand_w": list(cw), **r, "elo": elo}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["smoke", "full"], default="full")
    ap.add_argument("--out-dir", type=str, default="/workspace/runs/77-rust-nnue-v4-gen8")
    ap.add_argument("--gen7-dir", type=str, default="/workspace/runs/76-rust-nnue-v3-gen7")
    ap.add_argument("--gen6-dir", type=str, default="/workspace/runs/75-rust-nnue-v3-gen6")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    gen7_dir = Path(args.gen7_dir)
    gen6_dir = Path(args.gen6_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== Run 77 ({args.preset}, v4 224f + Phase-Gated + OpenRoads) | device={device} ({gpu_name}) | RAYON={os.environ.get('RAYON_NUM_THREADS','auto')} ===", flush=True)

    if args.preset == "smoke":
        cs = dict(s_mid=200, e_mid=50, s_open=160, e_open=40, shard=200, abl_p=20, sw_p=20, ho_p=20, ep_m=3, ep_o=4)
    else:
        cs = dict(s_mid=180000, e_mid=10000, s_open=120000, e_open=8000, shard=15000, abl_p=1000, sw_p=1000, ho_p=2000, ep_m=24, ep_o=30)

    spsa_p = json.loads((PLAYERS_DIR / "spsa_leaf_params_v1.json").read_text(encoding="utf-8"))
    mid_p = [float(x) for x in spsa_p["mid_params"]]
    open_p = [float(x) for x in spsa_p["open_params"]]
    default_p = list(catan_rs.default_leaf_params())

    g7_s_m = load_rn_list(gen7_dir / "gen7_mid_distill_single.json")
    g7_s_o = load_rn_list(gen7_dir / "gen7_open_distill_single.json")
    g7_e_m = load_rn_list(gen7_dir / "gen7_mid_ens7.json")
    g7_e_o = load_rn_list(gen7_dir / "gen7_open_ens7.json")
    g6_e_m = load_rn_list(gen6_dir / "gen6_mid_ens5.json")
    g6_e_o = load_rn_list(gen6_dir / "gen6_open_ens5.json")
    rnv2_m = load_rn_list(PLAYERS_DIR / "nnue_mid_v2_ens5.json")
    rnv2_o = load_rn_list(PLAYERS_DIR / "nnue_open_v2_ens5.json")

    print("\n=== PHASE 1: Gen-8 Pure ~2,210-Elo 224-Feature Collection (eval_opening_roads=True) ===", flush=True)
    Xs, yws, yvs, vss, auxs, gs = collect_mid_sharded_v4(
        shards_dir, "g8_g7single_mid", cs["s_mid"], cs["shard"], 78_000_001, 2_000_000,
        mid_p, open_p, g7_s_m, g7_s_o, GEN7_W, eval_opening_roads=True,
    )
    Xe, ywe, yve, vse, auxe, ge = collect_mid_sharded_v4(
        shards_dir, "g8_g7ens7_mid", cs["e_mid"], max(200, cs["shard"] // 4), 78_500_001, 2_300_000,
        mid_p, open_p, g7_e_m, g7_e_o, GEN7_W, eval_opening_roads=True,
    )
    X_mid = np.concatenate([Xs, Xe], axis=0)
    yw_mid = np.concatenate([yws, ywe], axis=0)
    yv_mid = np.concatenate([yvs, yve], axis=0)
    vs_mid = np.concatenate([vss, vse], axis=0)
    aux_mid = np.concatenate([auxs, auxe], axis=0)
    g_mid = np.concatenate([gs, ge], axis=0)
    sw_mid = np.concatenate([np.ones(len(yws), dtype=np.float32), np.full(len(ywe), 2.5, dtype=np.float32)])

    X0s, X1s, oyws, oyvs, ogs = collect_open_sharded_v4(
        shards_dir, "g8_g7single_open", cs["s_open"], cs["shard"], 79_000_001, 2_000_000,
        mid_p, open_p, g7_s_m, g7_s_o, GEN7_W, onpolicy_prob=0.55, eval_opening_roads=True,
    )
    X0e, X1e, oywe, oyve, oge = collect_open_sharded_v4(
        shards_dir, "g8_g7ens7_open", cs["e_open"], max(200, cs["shard"] // 4), 79_500_001, 2_300_000,
        mid_p, open_p, g7_e_m, g7_e_o, GEN7_W, onpolicy_prob=0.55, eval_opening_roads=True,
    )
    X0_open = np.concatenate([X0s, X0e], axis=0)
    X1_open = np.concatenate([X1s, X1e], axis=0)
    yw_open = np.concatenate([oyws, oywe], axis=0)
    yv_open = np.concatenate([oyvs, oyve], axis=0)
    g_open = np.concatenate([ogs, oge], axis=0)
    sw_open = np.concatenate([np.ones(len(oyws), dtype=np.float32), np.full(len(oywe), 2.5, dtype=np.float32)])
    print(f"Gen-8 Pure 224f Dataset: Mid={len(yw_mid):,} rows ({X_mid.shape[1]}f), Open={len(yw_open):,} games", flush=True)

    print("\n=== PHASE 2: Controlled v4 Feature + 3-Stage Phase-Gated + Width Ablations ===", flush=True)
    mid_specs = [
        ("V0_176d_1H_512x256", dict(in_dim=176, h1=512, h2=256, num_heads=1)),
        ("V1_224d_1H_512x256", dict(in_dim=224, h1=512, h2=256, num_heads=1)),
        ("V2_224d_3H_Phase_512x256", dict(in_dim=224, h1=512, h2=256, num_heads=3)),
        ("V3_224d_3H_Phase_640x256", dict(in_dim=224, h1=640, h2=256, num_heads=3)),
        ("V4_224d_1H_640x256", dict(in_dim=224, h1=640, h2=256, num_heads=1)),
    ]
    mid_abls = []
    for name, sp in mid_specs:
        cfg_m, met = train_mid_v4_gpu(
            X_mid, yw_mid, yv_mid, vs_mid, aux_mid, g_mid, sw_mid, device,
            epochs=cs["ep_m"], seed=7800, val_mod=0, tag=name, **sp,
        )
        mr = eval_m(
            f"[Abl-Mid] {name} vs Gen7-Single", mid_p, open_p,
            [load_rn_single(cfg_m)], g7_s_o, GEN7_W, g7_s_m, g7_s_o, GEN7_W,
            cs["abl_p"], 77_100_001, extra_kw=dict(cand_eval_opening_roads=True, opp_eval_opening_roads=True),
        )
        mid_abls.append({"name": name, "spec": sp, "metrics": met, "match": mr})
    best_mid = max(mid_abls, key=lambda r: (r["match"]["win_rate"], -r["metrics"]["val_bce"]))
    print(f"--> WINNER Midgame v4: {best_mid['name']} (WR={100*best_mid['match']['win_rate']:.2f}%, bce={best_mid['metrics']['val_bce']:.4f})", flush=True)

    open_specs = [
        ("O0_176d_384x128", dict(in_dim=176, h1=384, h2=128)),
        ("O1_224d_384x128", dict(in_dim=224, h1=384, h2=128)),
        ("O2_224d_512x128", dict(in_dim=224, h1=512, h2=128)),
    ]
    open_abls = []
    for name, sp in open_specs:
        cfg_o, met = train_open_v4_gpu(
            X0_open, X1_open, yw_open, yv_open, g_open, sw_open, device,
            epochs=cs["ep_o"], seed=8800, val_mod=0, tag=name, **sp,
        )
        orr = eval_m(
            f"[Abl-Open] {name} vs Gen7-Single", mid_p, open_p,
            g7_s_m, [load_rn_single(cfg_o)], GEN7_W, g7_s_m, g7_s_o, GEN7_W,
            cs["abl_p"], 77_150_001, extra_kw=dict(cand_eval_opening_roads=True, opp_eval_opening_roads=True),
        )
        open_abls.append({"name": name, "spec": sp, "metrics": met, "match": orr})
    best_open = max(open_abls, key=lambda r: (r["match"]["win_rate"], -r["metrics"]["val_bce"]))
    print(f"--> WINNER Opening v4: {best_open['name']} (WR={100*best_open['match']['win_rate']:.2f}%, bce={best_open['metrics']['val_bce']:.4f})", flush=True)

    print("\n=== PHASE 3: Training 7-Model Diverse Gen-8 Ensemble ===", flush=True)
    msp, osp = best_mid["spec"], best_open["spec"]
    bh1, bh2, bnh = msp["h1"], msp["h2"], msp["num_heads"]
    mid_shapes = [
        (bh1, bh2, 781, 0),
        (bh1, 192, 782, 1),
        (min(768, bh1 + 64), bh2, 783, 2),
        (max(448, bh1 - 64), bh2, 784, 3),
        (bh1, 224, 785, 4),
        (bh1, bh2, 786, 5),
        (max(512, bh1 - 64), 192, 787, 6),
    ]
    g8_mid_cfgs, g8_mid_mets = [], []
    for h1, h2, sd, fm in mid_shapes:
        c, m = train_mid_v4_gpu(
            X_mid, yw_mid, yv_mid, vs_mid, aux_mid, g_mid, sw_mid, device,
            in_dim=msp["in_dim"], h1=h1, h2=h2, num_heads=bnh,
            epochs=cs["ep_m"], n_folds=7, val_mod=fm, seed=sd, tag="Gen8-Mid",
        )
        g8_mid_cfgs.append(c); g8_mid_mets.append(m)

    oh1, oh2 = osp["h1"], osp["h2"]
    open_shapes = [
        (oh1, oh2, 881, 0),
        (max(320, oh1 - 64), oh2, 882, 1),
        (oh1, 96, 883, 2),
        (min(576, oh1 + 64), oh2, 884, 3),
        (oh1, 160, 885, 4),
        (oh1, oh2, 886, 5),
        (max(320, oh1 - 64), 96, 887, 6),
    ]
    g8_open_cfgs, g8_open_mets = [], []
    for h1, h2, sd, fm in open_shapes:
        c, m = train_open_v4_gpu(
            X0_open, X1_open, yw_open, yv_open, g_open, sw_open, device,
            in_dim=osp["in_dim"], h1=h1, h2=h2,
            epochs=cs["ep_o"], n_folds=7, val_mod=fm, seed=sd, tag="Gen8-Open",
        )
        g8_open_cfgs.append(c); g8_open_mets.append(m)

    (out_dir / "gen8_mid_ens7.json").write_text(json.dumps({"models": g8_mid_cfgs}), encoding="utf-8")
    (out_dir / "gen8_open_ens7.json").write_text(json.dumps({"models": g8_open_cfgs}), encoding="utf-8")
    g8_m7 = [load_rn_single(c) for c in g8_mid_cfgs]
    g8_o7 = [load_rn_single(c) for c in g8_open_cfgs]

    print("\n--- Gen-8 Weight Sweep vs Gen7-Single (=Gen7-Ens7 Elo, 5x faster!) ---", flush=True)
    sweep_res = []
    for sw_c in [(0.8, 22.0, 0.0, 20.0), (0.8, 26.0, 0.0, 22.0), (0.6, 22.0, 0.0, 20.0), (1.0, 24.0, 0.0, 20.0)]:
        r = eval_m(
            f"Gen8-Ens7 mid({sw_c[0]},{sw_c[1]})+open({sw_c[2]},{sw_c[3]})",
            mid_p, open_p, g8_m7, g8_o7, sw_c, g7_s_m, g7_s_o, GEN7_W,
            cs["sw_p"], 77_200_001, extra_kw=dict(cand_eval_opening_roads=True, opp_eval_opening_roads=True),
        )
        sweep_res.append({"w": list(sw_c), **r})
    best_sw = max(sweep_res, key=lambda r: (r["win_rate"], r["vp_diff"]))
    g8_w = tuple(best_sw["w"])

    print(f"\n--- Gen8-Ens7 Untouched 4,000-Game Rust Holdouts (w={g8_w}) ---", flush=True)
    ho_g7_fair = eval_m("[Holdout] Gen8-Ens7(OR) vs Gen7-Ens7(OR)", mid_p, open_p, g8_m7, g8_o7, g8_w, g7_e_m, g7_e_o, GEN7_W, cs["ho_p"], 77_300_001, extra_kw=dict(cand_eval_opening_roads=True, opp_eval_opening_roads=True))
    ho_g7_full = eval_m("[Holdout] Gen8-Ens7(OR+B16x5) vs Gen7-Ens7", mid_p, open_p, g8_m7, g8_o7, g8_w, g7_e_m, g7_e_o, GEN7_W, cs["ho_p"], 77_310_001, extra_kw=dict(cand_eval_opening_roads=True, cand_beam_width=16, cand_max_depth=5))
    ho_g6 = eval_m("[Holdout] Gen8-Ens7(OR+B16x5) vs Gen6-Ens5", mid_p, open_p, g8_m7, g8_o7, g8_w, g6_e_m, g6_e_o, GEN6_W, cs["ho_p"], 77_320_001, extra_kw=dict(cand_eval_opening_roads=True, cand_beam_width=16, cand_max_depth=5))
    ho_v2 = eval_m("[Holdout] Gen8-Ens7(OR+B16x5) vs RN-v2", mid_p, open_p, g8_m7, g8_o7, g8_w, rnv2_m, rnv2_o, RN_V2_W, cs["ho_p"], 77_330_001, extra_kw=dict(cand_eval_opening_roads=True, cand_beam_width=16, cand_max_depth=5))
    ho_pv2 = eval_m("[Holdout] Gen8-Ens7(OR+B16x5) vs Rust P V2", mid_p, open_p, g8_m7, g8_o7, g8_w, None, None, (1.0, 0.0, 1.0, 0.0), cs["ho_p"], 77_340_001, opp_params=default_p, opp_open_params=default_p, extra_kw=dict(cand_eval_opening_roads=True, cand_beam_width=16, cand_max_depth=5))

    print("\n=== PHASE 4: Super-Distilling Gen8-Ens7 -> Fast Single Net ===", flush=True)
    soft_mid = eval_folded_batch_gpu(g8_mid_cfgs, X_mid, device)
    dm_cfg, dm_met = train_mid_v4_gpu(
        X_mid, yw_mid, yv_mid, vs_mid, aux_mid, g_mid, sw_mid, device,
        in_dim=msp["in_dim"], h1=bh1, h2=bh2, num_heads=bnh,
        dropout=0.06, wd=3e-4, lr=1.5e-3, epochs=cs["ep_m"] + 4, n_folds=7, val_mod=0, seed=789,
        soft_logits=soft_mid, distill_alpha=0.70, tag="Gen8-Distill-Mid",
    )
    soft_o0 = eval_folded_batch_gpu(g8_open_cfgs, X0_open, device)
    soft_o1 = eval_folded_batch_gpu(g8_open_cfgs, X1_open, device)
    do_cfg, do_met = train_open_v4_gpu(
        X0_open, X1_open, yw_open, yv_open, g_open, sw_open, device,
        in_dim=osp["in_dim"], h1=oh1, h2=oh2,
        dropout=0.06, wd=3e-4, lr=1.5e-3, epochs=cs["ep_o"] + 4, n_folds=7, val_mod=0, seed=889,
        soft_logits=0.5 * (soft_o0 - soft_o1), distill_alpha=0.70, tag="Gen8-Distill-Open",
    )
    (out_dir / "gen8_mid_distill_single.json").write_text(json.dumps(dm_cfg), encoding="utf-8")
    (out_dir / "gen8_open_distill_single.json").write_text(json.dumps(do_cfg), encoding="utf-8")

    ho_dg7 = eval_m("[Holdout] Gen8-Distill-Single(OR) vs Gen7-Ens7(OR)", mid_p, open_p, [load_rn_single(dm_cfg)], [load_rn_single(do_cfg)], g8_w, g7_e_m, g7_e_o, GEN7_W, cs["ho_p"], 77_350_001, extra_kw=dict(cand_eval_opening_roads=True, opp_eval_opening_roads=True))
    ho_dg8 = eval_m("[Holdout] Gen8-Distill-Single(OR) vs Gen8-Ens7(OR)", mid_p, open_p, [load_rn_single(dm_cfg)], [load_rn_single(do_cfg)], g8_w, g8_m7, g8_o7, g8_w, cs["ho_p"], 77_360_001, extra_kw=dict(cand_eval_opening_roads=True, opp_eval_opening_roads=True))

    summary = {
        "mid_rows": int(len(yw_mid)), "open_games": int(len(yw_open)),
        "ablations": {"mid": mid_abls, "open": open_abls, "best_mid": best_mid["name"], "best_open": best_open["name"]},
        "mid_metrics": g8_mid_mets, "open_metrics": g8_open_mets,
        "sweep": sweep_res, "best_weights": list(g8_w),
        "holdouts": {
            "vs_gen7_fair_or": ho_g7_fair, "vs_gen7_full": ho_g7_full,
            "vs_gen6": ho_g6, "vs_rn_v2": ho_v2, "vs_pv2": ho_pv2,
            "distill_vs_gen7": ho_dg7, "distill_vs_gen8": ho_dg8,
        },
        "distill_metrics": {"mid": dm_met, "open": do_met},
    }
    (out_dir / "run77_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Summary saved to {out_dir / 'run77_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

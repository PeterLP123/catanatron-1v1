"""Multi-Generation 224-Feature v4 Self-Play RL + GPU-Resident SWA-4 Born-Again Ensemble Distillation.

Systems Architecture (zero host-RAM thrashing, 100x faster training prep):
- Zero-RAM-accumulation resumable sharded collection on disk (supports tactical flags & SPSA-v2).
- Streams 224f shards directly into preallocated GPU tensors ONCE (~7 GB VRAM for 7.1M rows,
  ~10 GB VRAM for 10M rows, <1.5 GB peak host RAM!).
- Computes exact float64 fold mean/std, on-the-fly standardization, GPU ROC-AUC, and teacher soft
  logits 100% on GPU (0.01s prep per model, zero CPU memory-reclaim stalls).
- Strictly non-regressing Last-4-Epoch Cosine SWA (`swa_last_k=4`) + per-model disk caching.
- Trains Teacher Ensemble (`--ens-size 7` or `10`) -> Born-Again Students (`BA-Ens7`, `BA-Ens5`,
  and ultra-fast `512x192` + `384x128` `Distill-Fast`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import catan_rs
import numpy as np
import torch
import torch.nn.functional as F

from train_run77_v4_gen8 import (
    GEN7_W,
    IN_DIM_V4,
    PLAYERS_DIR,
    RN_V2_W,
    PhaseResNnueMLP,
    elo_from_wr,
    eval_m,
    export_folded_v4,
    load_rn_list,
    load_rn_single,
)


def collect_mid_disk_v4(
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
    w: tuple[float, float, float, float],
    *,
    eval_opening_roads: bool = True,
    opening_roads_p3: bool = False,
    tactical_endturn_fix: bool = False,
    steal_bonus: float = 1.35,
    preroll_knight_thresh: float = 0.8,
) -> None:
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / shard_size))
    done = 0
    total_rows = 0
    t_all = time.time()
    for s_idx in range(n_shards):
        g_this = min(shard_size, total_games - done)
        if g_this <= 0:
            break
        sp = shards_dir / f"{tag}_s{s_idx:03d}_n{g_this}.npz"
        if sp.exists():
            with np.load(sp) as d:
                n_r = len(d["yw"])
            total_rows += n_r
            print(f"  [{tag}] cached shard {s_idx+1}/{n_shards}: {n_r:,} rows ({sp.name})", flush=True)
        else:
            res = catan_rs.collect_selfplay_data(
                mid_p, open_p, mid_nnue, open_nnue, w[0], w[1], w[2], w[3],
                num_games=g_this, seed=base_seed + done * 131,
                beam_width=10, max_depth=4, open_eps=0.16, mid_eps=0.11, samples_per_game=12,
                steal_bonus=steal_bonus, preroll_knight_thresh=preroll_knight_thresh,
                eval_opening_roads=eval_opening_roads,
                opening_roads_p3=opening_roads_p3,
                tactical_endturn_fix=tactical_endturn_fix,
            )
            nf = int(res["num_features"])
            X = np.frombuffer(res["features_bytes"], dtype="<f4").reshape(-1, nf).copy()
            yw = np.frombuffer(res["y_win_bytes"], dtype="<f4").copy()
            yv = np.frombuffer(res["y_vp_diff_bytes"], dtype="<f4").copy()
            vs = np.frombuffer(res["v_search_bytes"], dtype="<f4").copy()
            aux = np.frombuffer(res["y_aux_bytes"], dtype="<f4").reshape(-1, 4).copy()
            g = np.frombuffer(res["game_ids_bytes"], dtype="<u4").copy() + np.uint32(gid_offset + done)
            np.savez(sp, X=X, yw=yw, yv=yv, vs=vs, aux=aux, g=g)
            n_r = len(yw)
            total_rows += n_r
            gps = g_this / max(res["elapsed_sec"], 1e-6)
            eta = ((total_games - done - g_this) / max(gps, 1e-6)) / 60.0
            print(
                f"  [{tag}] shard {s_idx+1}/{n_shards}: {n_r:,} rows in {res['elapsed_sec']:.1f}s "
                f"({gps:.1f} g/s) | total {done+g_this:,}/{total_games:,} | ETA {eta:.1f}m",
                flush=True,
            )
            del X, yw, yv, vs, aux, g, res
        done += g_this
    print(f"  [{tag}] READY ON DISK: {total_rows:,} rows ({time.time()-t_all:.1f}s wall)", flush=True)


def collect_open_disk_v4(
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
    w: tuple[float, float, float, float],
    *,
    onpolicy_prob: float = 0.55,
    eval_opening_roads: bool = True,
    opening_roads_p3: bool = False,
    tactical_endturn_fix: bool = False,
    steal_bonus: float = 1.35,
    preroll_knight_thresh: float = 0.8,
) -> None:
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / shard_size))
    done = 0
    total_rows = 0
    t_all = time.time()
    for s_idx in range(n_shards):
        g_this = min(shard_size, total_games - done)
        if g_this <= 0:
            break
        sp = shards_dir / f"{tag}_s{s_idx:03d}_n{g_this}.npz"
        if sp.exists():
            with np.load(sp) as d:
                n_r = len(d["yw"])
            total_rows += n_r
            print(f"  [{tag}] cached shard {s_idx+1}/{n_shards}: {n_r:,} games ({sp.name})", flush=True)
        else:
            res = catan_rs.collect_opening_rct_data(
                mid_p, open_p, mid_nnue, w[0], w[1],
                num_games=g_this, seed=base_seed + done * 137,
                beam_width=10, max_depth=4, top_k_open=10,
                open_nnue=open_nnue, open_spsa_weight=w[2], open_nnue_weight=w[3],
                onpolicy_prob=onpolicy_prob,
                steal_bonus=steal_bonus, preroll_knight_thresh=preroll_knight_thresh,
                eval_opening_roads=eval_opening_roads,
                opening_roads_p3=opening_roads_p3,
                tactical_endturn_fix=tactical_endturn_fix,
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
            n_r = len(yw)
            total_rows += n_r
            gps = g_this / max(res["elapsed_sec"], 1e-6)
            eta = ((total_games - done - g_this) / max(gps, 1e-6)) / 60.0
            print(
                f"  [{tag}] shard {s_idx+1}/{n_shards}: {n_r:,} games in {res['elapsed_sec']:.1f}s "
                f"({gps:.1f} g/s) | total {done+g_this:,}/{total_games:,} | ETA {eta:.1f}m",
                flush=True,
            )
            del X, yw_r, yv_r, g_r, X0, X1, yw, yv, g, res
        done += g_this
    print(f"  [{tag}] READY ON DISK: {total_rows:,} games ({time.time()-t_all:.1f}s wall)", flush=True)


def stream_v4_mid_pool_to_gpu(
    gen_dirs_and_weights: list[tuple[Path, float, float]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream 224f midgame shards directly into GPU VRAM (zero large host RAM allocation!)."""
    t0 = time.time()
    meta: list[tuple[Path, float, int, int]] = []
    total_rows = 0
    for g_idx, (gdir, w_single, w_ens) in enumerate(gen_dirs_and_weights):
        sdir = gdir / "shards"
        files = sorted(sdir.glob("*_mid_*.npz"))
        assert files, f"No mid shards in {sdir}"
        gid_shift = g_idx * 5_000_000
        n_g = 0
        for p in files:
            with np.load(p) as d:
                nr = int(d["yw"].shape[0])
            w = w_ens if "ens" in p.name else w_single
            meta.append((p, w, nr, gid_shift))
            total_rows += nr
            n_g += nr
        print(f"  [Pool-Mid] {gdir.name}: {n_g:,} rows (w_single={w_single}, w_ens={w_ens})", flush=True)

    X_g = torch.empty((total_rows, IN_DIM_V4), dtype=torch.float32, device=device)
    yw_g = torch.empty(total_rows, dtype=torch.float32, device=device)
    yv_g = torch.empty(total_rows, dtype=torch.float32, device=device)
    vs_g = torch.empty(total_rows, dtype=torch.float32, device=device)
    aux_g = torch.empty((total_rows, 4), dtype=torch.float32, device=device)
    gids_g = torch.empty(total_rows, dtype=torch.int64, device=device)
    sw_g = torch.empty(total_rows, dtype=torch.float32, device=device)

    pos = 0
    for p, w, nr, gid_shift in meta:
        with np.load(p) as d:
            X_g[pos : pos + nr].copy_(torch.from_numpy(d["X"]))
            yw_g[pos : pos + nr].copy_(torch.from_numpy(d["yw"].astype(np.float32, copy=False)))
            yv_g[pos : pos + nr].copy_(torch.from_numpy(d["yv"].astype(np.float32, copy=False)))
            vs_g[pos : pos + nr].copy_(torch.from_numpy(d["vs"].astype(np.float32, copy=False)))
            aux_g[pos : pos + nr].copy_(torch.from_numpy(d["aux"].astype(np.float32, copy=False)))
            gids_g[pos : pos + nr].copy_(torch.from_numpy(d["g"].astype(np.int64) + gid_shift))
            sw_g[pos : pos + nr].fill_(w)
        pos += nr
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
    print(f"  [Pool-Mid -> GPU] Streamed {total_rows:,} rows in {time.time()-t0:.1f}s | VRAM={vram_gb:.2f} GB", flush=True)
    return X_g, yw_g, yv_g, vs_g, aux_g, gids_g, sw_g


def stream_v4_open_pool_to_gpu(
    gen_dirs_and_weights: list[tuple[Path, float, float]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stream 224f opening shards directly into GPU VRAM."""
    t0 = time.time()
    meta: list[tuple[Path, float, int, int]] = []
    total_games = 0
    for g_idx, (gdir, w_single, w_ens) in enumerate(gen_dirs_and_weights):
        sdir = gdir / "shards"
        files = sorted(sdir.glob("*_open_*.npz"))
        assert files, f"No open shards in {sdir}"
        gid_shift = g_idx * 5_000_000
        n_g = 0
        for p in files:
            with np.load(p) as d:
                nr = int(d["yw"].shape[0])
            w = w_ens if "ens" in p.name else w_single
            meta.append((p, w, nr, gid_shift))
            total_games += nr
            n_g += nr
        print(f"  [Pool-Open] {gdir.name}: {n_g:,} games (w_single={w_single}, w_ens={w_ens})", flush=True)

    X0_g = torch.empty((total_games, IN_DIM_V4), dtype=torch.float32, device=device)
    X1_g = torch.empty((total_games, IN_DIM_V4), dtype=torch.float32, device=device)
    yw_g = torch.empty(total_games, dtype=torch.float32, device=device)
    yv_g = torch.empty(total_games, dtype=torch.float32, device=device)
    gids_g = torch.empty(total_games, dtype=torch.int64, device=device)
    sw_g = torch.empty(total_games, dtype=torch.float32, device=device)

    pos = 0
    for p, w, nr, gid_shift in meta:
        with np.load(p) as d:
            X0_g[pos : pos + nr].copy_(torch.from_numpy(d["X0"]))
            X1_g[pos : pos + nr].copy_(torch.from_numpy(d["X1"]))
            yw_g[pos : pos + nr].copy_(torch.from_numpy(d["yw"].astype(np.float32, copy=False)))
            yv_g[pos : pos + nr].copy_(torch.from_numpy(d["yv"].astype(np.float32, copy=False)))
            gids_g[pos : pos + nr].copy_(torch.from_numpy(d["g"].astype(np.int64) + gid_shift))
            sw_g[pos : pos + nr].fill_(w)
        pos += nr
    torch.cuda.synchronize()
    vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
    print(f"  [Pool-Open -> GPU] Streamed {total_games:,} games in {time.time()-t0:.1f}s | VRAM={vram_gb:.2f} GB", flush=True)
    return X0_g, X1_g, yw_g, yv_g, gids_g, sw_g


@torch.no_grad()
def roc_auc_gpu(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
    pos = y_true > 0.5
    n_pos = int(pos.sum().item())
    n_neg = int(y_true.numel()) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = torch.argsort(y_score)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, y_score.numel() + 1, device=y_score.device, dtype=torch.float64)
    sum_pos = float(ranks[pos].sum().item())
    return (sum_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


@torch.no_grad()
def compute_stats_gpu(X_g: torch.Tensor, idx: torch.Tensor, chunk: int = 500_000) -> tuple[torch.Tensor, torch.Tensor]:
    d = X_g.shape[1]
    s1 = torch.zeros(d, dtype=torch.float64, device=X_g.device)
    s2 = torch.zeros(d, dtype=torch.float64, device=X_g.device)
    n = int(idx.numel())
    for start in range(0, n, chunk):
        sub = X_g[idx[start : start + chunk]].double()
        s1 += sub.sum(dim=0)
        s2 += (sub * sub).sum(dim=0)
    mean = s1 / max(n, 1)
    var = torch.clamp(s2 / max(n, 1) - mean * mean, min=0.0)
    return mean.float(), torch.sqrt(var).float()


@torch.no_grad()
def eval_folded_gpu_tensor(cfgs: list[dict[str, Any]], X_g: torch.Tensor, batch_size: int = 131072) -> torch.Tensor:
    device = X_g.device
    models_t = []
    for cfg in cfgs:
        h1, h2 = int(cfg["h1"]), int(cfg["h2"])
        in_dim = int(cfg.get("in_dim", len(cfg["w1"]) // h1))
        w1 = torch.tensor(cfg["w1"], dtype=torch.float32, device=device).view(h1, in_dim)
        b1 = torch.tensor(cfg["b1"], dtype=torch.float32, device=device)
        w2 = torch.tensor(cfg["w2"], dtype=torch.float32, device=device).view(h2, h1)
        b2 = torch.tensor(cfg["b2"], dtype=torch.float32, device=device)
        w3 = torch.tensor(cfg["w3"], dtype=torch.float32, device=device).view(1, h2)
        b3 = torch.tensor([float(cfg["b3"])], dtype=torch.float32, device=device)
        ws = torch.tensor(cfg["w_skip"], dtype=torch.float32, device=device) if cfg.get("w_skip") else None
        models_t.append((in_dim, w1, b1, w2, b2, w3, b3, ws))

    inv_n = 1.0 / len(models_t)
    out = torch.empty(X_g.shape[0], dtype=torch.float32, device=device)
    for start in range(0, X_g.shape[0], batch_size):
        xb = X_g[start : start + batch_size]
        acc = torch.zeros(xb.shape[0], dtype=torch.float32, device=device)
        for in_dim, w1, b1, w2, b2, w3, b3, ws in models_t:
            x = xb[:, :in_dim]
            a1 = F.relu(F.linear(x, w1, b1))
            a2 = F.relu(F.linear(a1, w2, b2))
            logit = F.linear(a2, w3, b3).squeeze(-1)
            if ws is not None:
                logit = logit + (x @ ws)
            acc += logit
        out[start : start + batch_size] = acc * inv_n
    return out


def avg_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    inv = 1.0 / len(states)
    for k in states[0]:
        acc = states[0][k].float().clone()
        for s in states[1:]:
            acc += s[k].float()
        out[k] = (acc * inv).to(states[0][k].dtype)
    return out


def train_mid_gpu(
    X_g: torch.Tensor,
    yw_g: torch.Tensor,
    yv_g: torch.Tensor,
    vs_g: torch.Tensor,
    aux_g: torch.Tensor,
    gids_g: torch.Tensor,
    sw_g: torch.Tensor,
    *,
    h1: int = 640,
    h2: int = 256,
    use_aux: bool = True,
    search_blend: float = 0.20,
    dropout: float = 0.14,
    wd: float = 6e-4,
    lr: float = 1.35e-3,
    epochs: int = 22,
    batch_size: int = 8192,
    n_folds: int = 7,
    val_mod: int = 0,
    seed: int = 7901,
    soft_logits_g: torch.Tensor | None = None,
    distill_alpha: float = 0.0,
    swa_last_k: int = 4,
    tag: str = "Mid",
) -> tuple[dict[str, Any], dict[str, Any]]:
    device = X_g.device
    torch.manual_seed(seed)
    np.random.seed(seed)

    val_mask = (gids_g % n_folds) == val_mod
    tr_idx = torch.nonzero(~val_mask, as_tuple=False).squeeze(-1)
    va_idx = torch.nonzero(val_mask, as_tuple=False).squeeze(-1)

    mean_g, raw_std_g = compute_stats_gpu(X_g, tr_idx)
    inv_std_g = torch.where(raw_std_g < 1e-3, torch.zeros_like(raw_std_g), 1.0 / torch.clamp(raw_std_g, min=1e-3))

    if soft_logits_g is not None and distill_alpha > 0.0:
        target_all = (1.0 - distill_alpha) * yw_g + distill_alpha * torch.sigmoid(soft_logits_g)
    elif search_blend > 0.0:
        target_all = (1.0 - search_blend) * yw_g + search_blend * torch.sigmoid(vs_g)
    else:
        target_all = yw_g

    yw_va = yw_g[va_idx]
    sw_va = sw_g[va_idx]
    hi_mask = sw_va >= (sw_va.max() - 1e-6)
    has_hi = bool(hi_mask.any().item())

    model = PhaseResNnueMLP(IN_DIM_V4, h1, h2, dropout=dropout, num_heads=1, use_aux=use_aux).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n_tr = int(tr_idx.numel())
    n_va = int(va_idx.numel())
    best_bce, best_auc, best_hi_bce, best_hi_auc, best_state = 1e9, 0.0, 1e9, 0.0, None
    swa_states: list[dict[str, torch.Tensor]] = []
    t0 = time.time()

    @torch.no_grad()
    def eval_va() -> tuple[float, float, float, float]:
        model.eval()
        va_l = torch.empty(n_va, dtype=torch.float32, device=device)
        for s in range(0, n_va, 65536):
            idx = va_idx[s : s + 65536]
            xb = (X_g[idx] - mean_g) * inv_std_g
            va_l[s : s + idx.numel()] = model(xb)[0]
        va_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
        va_auc = roc_auc_gpu(yw_va, va_l)
        if has_hi:
            hi_bce = float(F.binary_cross_entropy_with_logits(va_l[hi_mask], yw_va[hi_mask]).item())
            hi_auc = roc_auc_gpu(yw_va[hi_mask], va_l[hi_mask])
        else:
            hi_bce, hi_auc = va_bce, va_auc
        return va_bce, va_auc, hi_bce, hi_auc

    for ep in range(1, epochs + 1):
        model.train()
        perm = tr_idx[torch.randperm(n_tr, device=device)]
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = (X_g[idx] - mean_g) * inv_std_g
            logit, vp_p, aux_p = model(xb)
            wb = sw_g[idx]
            loss_vec = (
                F.binary_cross_entropy_with_logits(logit, target_all[idx], reduction="none")
                + 0.45 * F.huber_loss(vp_p, yv_g[idx], delta=0.25, reduction="none")
            )
            if aux_p is not None:
                ab = aux_g[idx]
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

        va_bce, va_auc, hi_bce, hi_auc = eval_va()
        if va_bce < best_bce:
            best_bce, best_auc, best_hi_bce, best_hi_auc = va_bce, va_auc, hi_bce, hi_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if swa_last_k > 1 and ep > epochs - swa_last_k:
            swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if ep in (1, epochs // 2, epochs):
            print(
                f"  [{tag} {h1}x{h2} s{seed} f{val_mod}] ep {ep:2d}/{epochs}: "
                f"bce={va_bce:.4f} (auc={va_auc:.4f}) | hi={hi_bce:.4f} (auc={hi_auc:.4f}) ({time.time()-t0:.1f}s)",
                flush=True,
            )

    used_swa = False
    if len(swa_states) >= 2:
        swa_sd = avg_state_dicts(swa_states)
        model.load_state_dict(swa_sd)
        s_bce, s_auc, s_hb, s_ha = eval_va()
        if s_bce < best_bce:
            best_bce, best_auc, best_hi_bce, best_hi_auc = s_bce, s_auc, s_hb, s_ha
            best_state = swa_sd
            used_swa = True

    model.load_state_dict(best_state)
    mean_np = mean_g.cpu().numpy()
    raw_std_np = raw_std_g.cpu().numpy()
    cfg = export_folded_v4(model, mean_np, raw_std_np)
    rn = load_rn_single(cfg)
    raw_va = X_g[va_idx[:256]].cpu().numpy()
    with torch.no_grad():
        py_l = model((X_g[va_idx[:256]] - mean_g) * inv_std_g)[0].cpu().numpy()
    rs_l = np.array([rn.eval_features(row.tolist()) for row in raw_va], dtype=np.float32)
    err = float(np.max(np.abs(py_l - rs_l)))
    assert err < 1e-4, f"Parity err: {err}"
    print(
        f"  [{tag} s{seed} parity] max |py-rust|={err:.2e} | best bce={best_bce:.4f} auc={best_auc:.4f} "
        f"hi_auc={best_hi_auc:.4f} swa={used_swa} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    del tr_idx, va_idx, target_all, model, opt, swa_states
    return cfg, {
        "h1": h1, "h2": h2, "seed": seed, "val_mod": val_mod, "used_swa": used_swa,
        "val_bce": best_bce, "val_auc": best_auc, "hi_bce": best_hi_bce, "hi_auc": best_hi_auc, "parity_err": err,
    }


def train_open_gpu(
    X0_g: torch.Tensor,
    X1_g: torch.Tensor,
    yw_g: torch.Tensor,
    yv_g: torch.Tensor,
    gids_g: torch.Tensor,
    sw_g: torch.Tensor,
    *,
    h1: int = 512,
    h2: int = 128,
    dropout: float = 0.22,
    wd: float = 1.5e-3,
    lr: float = 8e-4,
    epochs: int = 24,
    batch_size: int = 4096,
    n_folds: int = 7,
    val_mod: int = 0,
    seed: int = 8901,
    soft_logits_g: torch.Tensor | None = None,
    distill_alpha: float = 0.0,
    swa_last_k: int = 4,
    tag: str = "Open",
) -> tuple[dict[str, Any], dict[str, Any]]:
    device = X0_g.device
    torch.manual_seed(seed)
    np.random.seed(seed)
    val_mask = (gids_g % n_folds) == val_mod
    tr_idx = torch.nonzero(~val_mask, as_tuple=False).squeeze(-1)
    va_idx = torch.nonzero(val_mask, as_tuple=False).squeeze(-1)

    with torch.no_grad():
        xb_tr = torch.cat([X0_g[tr_idx], X1_g[tr_idx]], dim=0).double()
        mean_g = xb_tr.mean(dim=0).float()
        raw_std_g = xb_tr.std(dim=0, unbiased=False).float()
        del xb_tr
    inv_std_g = torch.where(raw_std_g < 1e-3, torch.zeros_like(raw_std_g), 1.0 / torch.clamp(raw_std_g, min=1e-3))

    if soft_logits_g is not None and distill_alpha > 0.0:
        target_all = (1.0 - distill_alpha) * yw_g + distill_alpha * torch.sigmoid(soft_logits_g)
    else:
        target_all = yw_g

    X0_va = (X0_g[va_idx] - mean_g) * inv_std_g
    X1_va = (X1_g[va_idx] - mean_g) * inv_std_g
    yw_va = yw_g[va_idx]

    model = PhaseResNnueMLP(IN_DIM_V4, h1, h2, dropout=dropout, num_heads=1, use_aux=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    n_tr = int(tr_idx.numel())
    best_bce, best_auc, best_state = 1e9, 0.0, None
    swa_states: list[dict[str, torch.Tensor]] = []
    t0 = time.time()

    @torch.no_grad()
    def eval_va() -> tuple[float, float]:
        model.eval()
        va_l = 0.5 * (model(X0_va)[0] - model(X1_va)[0])
        va_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
        va_auc = roc_auc_gpu(yw_va, va_l)
        return va_bce, va_auc

    for ep in range(1, epochs + 1):
        model.train()
        perm = tr_idx[torch.randperm(n_tr, device=device)]
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            x0 = (X0_g[idx] - mean_g) * inv_std_g
            x1 = (X1_g[idx] - mean_g) * inv_std_g
            l0, vp0, _ = model(x0)
            l1, vp1, _ = model(x1)
            wb = sw_g[idx]
            loss_vec = (
                F.binary_cross_entropy_with_logits(0.5 * (l0 - l1), target_all[idx], reduction="none")
                + 0.5 * F.huber_loss(0.5 * (vp0 - vp1), yv_g[idx], delta=0.25, reduction="none")
            )
            loss = (wb * loss_vec).sum() / wb.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        va_bce, va_auc = eval_va()
        if va_bce < best_bce:
            best_bce, best_auc = va_bce, va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if swa_last_k > 1 and ep > epochs - swa_last_k:
            swa_states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if ep in (1, epochs // 2, epochs):
            print(f"  [{tag} {h1}x{h2} s{seed} f{val_mod}] ep {ep:2d}/{epochs}: bce={va_bce:.4f} auc={va_auc:.4f} ({time.time()-t0:.1f}s)", flush=True)

    used_swa = False
    if len(swa_states) >= 2:
        swa_sd = avg_state_dicts(swa_states)
        model.load_state_dict(swa_sd)
        s_bce, s_auc = eval_va()
        if s_bce < best_bce:
            best_bce, best_auc = s_bce, s_auc
            best_state = swa_sd
            used_swa = True

    model.load_state_dict(best_state)
    cfg = export_folded_v4(model, mean_g.cpu().numpy(), raw_std_g.cpu().numpy())
    rn = load_rn_single(cfg)
    raw0 = X0_g[va_idx[:128]].cpu().numpy()
    raw1 = X1_g[va_idx[:128]].cpu().numpy()
    with torch.no_grad():
        py_l = (0.5 * (model(X0_va[:128])[0] - model(X1_va[:128])[0])).cpu().numpy()
    rs_l = np.array([0.5 * (rn.eval_features(r0.tolist()) - rn.eval_features(r1.tolist())) for r0, r1 in zip(raw0, raw1)], dtype=np.float32)
    err = float(np.max(np.abs(py_l - rs_l)))
    assert err < 1e-4, f"Open parity err: {err}"
    print(f"  [{tag} s{seed} parity] max |py-rust|={err:.2e} | best bce={best_bce:.4f} auc={best_auc:.4f} swa={used_swa}", flush=True)

    del tr_idx, va_idx, X0_va, X1_va, target_all, model, opt, swa_states
    return cfg, {"h1": h1, "h2": h2, "seed": seed, "val_mod": val_mod, "used_swa": used_swa, "val_bce": best_bce, "val_auc": best_auc, "parity_err": err}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-num", type=int, required=True, help="e.g., 10, 11, 12")
    ap.add_argument("--run-num", type=int, required=True, help="e.g., 79, 80, 81")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--prev-dir", type=str, required=True, help="Previous generation dir containing generator models")
    ap.add_argument("--prev-prefix", type=str, required=True, help="e.g., gen9, gen10")
    ap.add_argument("--pool-dirs", type=str, nargs="+", required=True, help="Ordered oldest->newest prior v4 gen dirs to pool with this gen")
    ap.add_argument("--mid-single-games", type=int, default=200000)
    ap.add_argument("--mid-ens-games", type=int, default=10000)
    ap.add_argument("--open-single-games", type=int, default=130000)
    ap.add_argument("--open-ens-games", type=int, default=6000)
    ap.add_argument("--ens-size", type=int, default=7, help="Teacher ensemble size (7 or 10)")
    ap.add_argument("--ba-ens-size", type=int, default=7, help="Born-Again student ensemble size (5 or 7)")
    ap.add_argument("--prev-weights", type=float, nargs=4, default=[0.738, 26.62, 0.0, 22.0])
    ap.add_argument("--params-json", type=str, default="", help="Optional custom SPSA LeafParams json")
    ap.add_argument("--tactical-endturn-fix", action="store_true")
    ap.add_argument("--opening-roads-p3", action="store_true")
    ap.add_argument("--beam-width", type=int, default=24)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--skip-extra-holdouts", action="store_true", help="Skip Gen7/RN-v2/Fast holdouts on RunPod (run locally for free)")
    args = ap.parse_args()

    gn = args.gen_num
    rn_id = args.run_num
    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    mcache = out_dir / "models_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    mcache.mkdir(parents=True, exist_ok=True)
    prev_dir = Path(args.prev_dir)
    pp = args.prev_prefix

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"=== Run {rn_id} (Gen-{gn} v4 224f GPU-Resident SWA-4 Ens{args.ens_size}->BA{args.ba_ens_size}) "
        f"| device={device} ({gpu_name}) | RAYON={os.environ.get('RAYON_NUM_THREADS','auto')} "
        f"| et={args.tactical_endturn_fix} p3={args.opening_roads_p3} ===",
        flush=True,
    )

    spsa_path = Path(args.params_json) if args.params_json else (PLAYERS_DIR / "spsa_leaf_params_v1.json")
    spsa_p = json.loads(spsa_path.read_text(encoding="utf-8"))
    mid_p = [float(x) for x in spsa_p["mid_params"]]
    open_p = [float(x) for x in spsa_p["open_params"]]
    steal_bonus = float(spsa_p.get("steal_bonus", 1.35))
    preroll_knight_thresh = float(spsa_p.get("preroll_knight_thresh", 0.8))
    base_spsa_p = json.loads((PLAYERS_DIR / "spsa_leaf_params_v1.json").read_text(encoding="utf-8"))
    base_mid_p = [float(x) for x in base_spsa_p["mid_params"]]
    base_open_p = [float(x) for x in base_spsa_p["open_params"]]
    default_p = list(catan_rs.default_leaf_params())
    prev_w = tuple(float(x) for x in args.prev_weights)

    prev_s_m_path = prev_dir / f"{pp}_mid_distill_fast.json"
    prev_s_o_path = prev_dir / f"{pp}_open_distill_fast.json"
    if not prev_s_m_path.exists():
        prev_s_m_path = prev_dir / f"{pp}_mid_distill_single.json"
        prev_s_o_path = prev_dir / f"{pp}_open_distill_single.json"
    prev_s_m = load_rn_list(prev_s_m_path)
    prev_s_o = load_rn_list(prev_s_o_path)

    for suffix in ("ba_ens7", "ba_ens5", "ens7"):
        cand_mp = prev_dir / f"{pp}_mid_{suffix}.json"
        cand_op = prev_dir / f"{pp}_open_{suffix}.json"
        if cand_mp.exists() and cand_op.exists():
            prev_champ_m_path, prev_champ_o_path = cand_mp, cand_op
            break
    prev_e_m = load_rn_list(prev_champ_m_path)
    prev_e_o = load_rn_list(prev_champ_o_path)
    print(f"Loaded prev generator: single={prev_s_m_path.name}, champ={prev_champ_m_path.name}", flush=True)

    g7_dir = Path("/workspace/runs/76-rust-nnue-v3-gen7")
    g7_e_m = load_rn_list(g7_dir / "gen7_mid_ens7.json")
    g7_e_o = load_rn_list(g7_dir / "gen7_open_ens7.json")
    rnv2_m = load_rn_list(PLAYERS_DIR / "nnue_mid_v2_ens5.json")
    rnv2_o = load_rn_list(PLAYERS_DIR / "nnue_open_v2_ens5.json")

    base_seed_m = (rn_id + 100) * 1_000_000 + 1
    base_seed_o = (rn_id + 100) * 1_000_000 + 500_001

    print(
        f"\n=== PHASE 1: Gen-{gn} Pure On-Policy 224-Feature Collection "
        f"({args.mid_single_games+args.mid_ens_games:,} mid, {args.open_single_games+args.open_ens_games:,} open) ===",
        flush=True,
    )
    collect_mid_disk_v4(
        shards_dir, f"g{gn}_single_mid", args.mid_single_games, 20000, base_seed_m, 0,
        mid_p, open_p, prev_s_m, prev_s_o, prev_w,
        eval_opening_roads=True, opening_roads_p3=args.opening_roads_p3,
        tactical_endturn_fix=args.tactical_endturn_fix,
        steal_bonus=steal_bonus, preroll_knight_thresh=preroll_knight_thresh,
    )
    if args.mid_ens_games > 0:
        collect_mid_disk_v4(
            shards_dir, f"g{gn}_ens_mid", args.mid_ens_games, 4000, base_seed_m + 300_000, 500_000,
            mid_p, open_p, prev_e_m, prev_e_o, prev_w,
            eval_opening_roads=True, opening_roads_p3=args.opening_roads_p3,
            tactical_endturn_fix=args.tactical_endturn_fix,
            steal_bonus=steal_bonus, preroll_knight_thresh=preroll_knight_thresh,
        )
    collect_open_disk_v4(
        shards_dir, f"g{gn}_single_open", args.open_single_games, 20000, base_seed_o, 0,
        mid_p, open_p, prev_s_m, prev_s_o, prev_w, onpolicy_prob=0.55,
        eval_opening_roads=True, opening_roads_p3=args.opening_roads_p3,
        tactical_endturn_fix=args.tactical_endturn_fix,
        steal_bonus=steal_bonus, preroll_knight_thresh=preroll_knight_thresh,
    )
    if args.open_ens_games > 0:
        collect_open_disk_v4(
            shards_dir, f"g{gn}_ens_open", args.open_ens_games, 4000, base_seed_o + 300_000, 500_000,
            mid_p, open_p, prev_e_m, prev_e_o, prev_w, onpolicy_prob=0.55,
            eval_opening_roads=True, opening_roads_p3=args.opening_roads_p3,
            tactical_endturn_fix=args.tactical_endturn_fix,
            steal_bonus=steal_bonus, preroll_knight_thresh=preroll_knight_thresh,
        )

    print(f"\n=== PHASE 2: Streaming Rolling Exponential Pool Directly to GPU ({len(args.pool_dirs)+1} v4 gens) ===", flush=True)
    all_dirs = [Path(p) for p in args.pool_dirs] + [out_dir]
    pool_spec = []
    for idx, d in enumerate(all_dirs):
        w_s = float(1.75 ** idx)
        w_e = float(w_s * 1.8)
        pool_spec.append((d, w_s, w_e))

    X_mid_g, yw_mid_g, yv_mid_g, vs_mid_g, aux_mid_g, g_mid_g, sw_mid_g = stream_v4_mid_pool_to_gpu(pool_spec, device)
    print(f"POOLED MID ON GPU: {X_mid_g.shape[0]:,} rows ({X_mid_g.shape[1]}f)", flush=True)

    print(f"\n=== PHASE 3A: Training Gen-{gn} {args.ens_size}-Model Wide Midgame Teacher Ensemble (SWA-4) ===", flush=True)
    all_mid_shapes = [
        (640, 256, rn_id * 100 + 1, 0),
        (704, 256, rn_id * 100 + 2, 1),
        (768, 256, rn_id * 100 + 3, 2),
        (640, 224, rn_id * 100 + 4, 3),
        (768, 288, rn_id * 100 + 5, 4),
        (576, 256, rn_id * 100 + 6, 5),
        (704, 224, rn_id * 100 + 7, 6),
        (768, 320, rn_id * 100 + 8, 0),
        (640, 288, rn_id * 100 + 9, 2),
        (704, 288, rn_id * 100 + 10, 4),
    ][: args.ens_size]
    mid_cfgs, mid_mets = [], []
    for h1, h2, sd, fm in all_mid_shapes:
        cp = mcache / f"ens_mid_s{sd}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            print(f"  [Gen{gn}-Mid s{sd}] loaded cached model (bce={d['met']['val_bce']:.4f})", flush=True)
            mid_cfgs.append(d["cfg"]); mid_mets.append(d["met"])
            continue
        c, m = train_mid_gpu(
            X_mid_g, yw_mid_g, yv_mid_g, vs_mid_g, aux_mid_g, g_mid_g, sw_mid_g,
            h1=h1, h2=h2, use_aux=True, search_blend=0.20, dropout=0.14, wd=6e-4, lr=1.35e-3,
            epochs=22, n_folds=7, val_mod=fm, seed=sd, swa_last_k=4, tag=f"Gen{gn}-Mid",
        )
        cp.write_text(json.dumps({"cfg": c, "met": m}), encoding="utf-8")
        mid_cfgs.append(c); mid_mets.append(m)

    (out_dir / f"gen{gn}_mid_ens{args.ens_size}.json").write_text(json.dumps({"models": mid_cfgs}), encoding="utf-8")

    print(f"\n=== PHASE 4A: Born-Again Midgame Self-Distillation (Ens{args.ens_size} -> BA-Ens{args.ba_ens_size} + Fast) ===", flush=True)
    soft_mid_g = eval_folded_gpu_tensor(mid_cfgs, X_mid_g)

    ba_mid_shapes = [
        (640, 256, rn_id * 100 + 71, 0),
        (704, 256, rn_id * 100 + 72, 1),
        (768, 256, rn_id * 100 + 73, 2),
        (640, 224, rn_id * 100 + 74, 3),
        (768, 288, rn_id * 100 + 75, 4),
        (576, 256, rn_id * 100 + 76, 5),
        (704, 288, rn_id * 100 + 77, 6),
    ][: args.ba_ens_size]
    ba_m_cfgs, ba_m_mets = [], []
    for h1, h2, sd, fm in ba_mid_shapes:
        cp = mcache / f"ba_mid_s{sd}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            print(f"  [Gen{gn}-BA-Mid s{sd}] loaded cached model (bce={d['met']['val_bce']:.4f})", flush=True)
            ba_m_cfgs.append(d["cfg"]); ba_m_mets.append(d["met"])
            continue
        c, m = train_mid_gpu(
            X_mid_g, yw_mid_g, yv_mid_g, vs_mid_g, aux_mid_g, g_mid_g, sw_mid_g,
            h1=h1, h2=h2, use_aux=True, search_blend=0.0, dropout=0.07, wd=3e-4, lr=1.35e-3,
            epochs=24, n_folds=7, val_mod=fm, seed=sd, soft_logits_g=soft_mid_g, distill_alpha=0.72,
            swa_last_k=4, tag=f"Gen{gn}-BA-Mid",
        )
        cp.write_text(json.dumps({"cfg": c, "met": m}), encoding="utf-8")
        ba_m_cfgs.append(c); ba_m_mets.append(m)

    fast_cp = mcache / f"fast_mid_s{rn_id*100+91}.json"
    if fast_cp.exists():
        d = json.loads(fast_cp.read_text(encoding="utf-8"))
        fast_m_cfg, fast_m_met = d["cfg"], d["met"]
        print(f"  [Gen{gn}-Fast-Mid] loaded cached (bce={fast_m_met['val_bce']:.4f})", flush=True)
    else:
        fast_m_cfg, fast_m_met = train_mid_gpu(
            X_mid_g, yw_mid_g, yv_mid_g, vs_mid_g, aux_mid_g, g_mid_g, sw_mid_g,
            h1=512, h2=192, use_aux=True, search_blend=0.0, dropout=0.05, wd=2.5e-4, lr=1.45e-3,
            epochs=26, n_folds=7, val_mod=0, seed=rn_id * 100 + 91, soft_logits_g=soft_mid_g, distill_alpha=0.75,
            swa_last_k=4, tag=f"Gen{gn}-Fast-Mid",
        )
        fast_cp.write_text(json.dumps({"cfg": fast_m_cfg, "met": fast_m_met}), encoding="utf-8")

    # Free ALL midgame GPU tensors before streaming Opening dataset!
    del X_mid_g, yw_mid_g, yv_mid_g, vs_mid_g, aux_mid_g, g_mid_g, sw_mid_g, soft_mid_g
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()

    X0_o_g, X1_o_g, yw_o_g, yv_o_g, g_o_g, sw_o_g = stream_v4_open_pool_to_gpu(pool_spec, device)
    print(f"\n=== PHASE 3B & 4B: Opening Teacher (Ens{args.ens_size}) + Born-Again (BA-Ens{args.ba_ens_size} + Fast) ===", flush=True)
    all_open_shapes = [
        (512, 128, rn_id * 100 + 51, 0),
        (448, 128, rn_id * 100 + 52, 1),
        (512, 96,  rn_id * 100 + 53, 2),
        (576, 128, rn_id * 100 + 54, 3),
        (384, 160, rn_id * 100 + 55, 4),
        (512, 128, rn_id * 100 + 56, 5),
        (448, 96,  rn_id * 100 + 57, 6),
        (576, 160, rn_id * 100 + 58, 1),
        (512, 160, rn_id * 100 + 59, 3),
        (640, 128, rn_id * 100 + 60, 5),
    ][: args.ens_size]
    open_cfgs, open_mets = [], []
    for h1, h2, sd, fm in all_open_shapes:
        cp = mcache / f"ens_open_s{sd}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            open_cfgs.append(d["cfg"]); open_mets.append(d["met"])
            continue
        c, m = train_open_gpu(
            X0_o_g, X1_o_g, yw_o_g, yv_o_g, g_o_g, sw_o_g,
            h1=h1, h2=h2, dropout=0.22, wd=1.5e-3, lr=8e-4, epochs=24,
            n_folds=7, val_mod=fm, seed=sd, swa_last_k=4, tag=f"Gen{gn}-Open",
        )
        cp.write_text(json.dumps({"cfg": c, "met": m}), encoding="utf-8")
        open_cfgs.append(c); open_mets.append(m)

    (out_dir / f"gen{gn}_open_ens{args.ens_size}.json").write_text(json.dumps({"models": open_cfgs}), encoding="utf-8")
    soft_open_g = 0.5 * (eval_folded_gpu_tensor(open_cfgs, X0_o_g) - eval_folded_gpu_tensor(open_cfgs, X1_o_g))

    ba_open_shapes = [
        (512, 128, rn_id * 100 + 81, 0),
        (448, 128, rn_id * 100 + 82, 1),
        (576, 128, rn_id * 100 + 83, 2),
        (512, 96,  rn_id * 100 + 84, 3),
        (384, 160, rn_id * 100 + 85, 4),
        (576, 160, rn_id * 100 + 86, 5),
        (512, 160, rn_id * 100 + 87, 6),
    ][: args.ba_ens_size]
    ba_o_cfgs, ba_o_mets = [], []
    for h1, h2, sd, fm in ba_open_shapes:
        cp = mcache / f"ba_open_s{sd}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            ba_o_cfgs.append(d["cfg"]); ba_o_mets.append(d["met"])
            continue
        c, m = train_open_gpu(
            X0_o_g, X1_o_g, yw_o_g, yv_o_g, g_o_g, sw_o_g,
            h1=h1, h2=h2, dropout=0.10, wd=5e-4, lr=9e-4, epochs=26,
            n_folds=7, val_mod=fm, seed=sd, soft_logits_g=soft_open_g, distill_alpha=0.72,
            swa_last_k=4, tag=f"Gen{gn}-BA-Open",
        )
        cp.write_text(json.dumps({"cfg": c, "met": m}), encoding="utf-8")
        ba_o_cfgs.append(c); ba_o_mets.append(m)

    fast_o_cfg, fast_o_met = train_open_gpu(
        X0_o_g, X1_o_g, yw_o_g, yv_o_g, g_o_g, sw_o_g,
        h1=384, h2=128, dropout=0.08, wd=4e-4, lr=1.0e-3, epochs=28,
        n_folds=7, val_mod=0, seed=rn_id * 100 + 92, soft_logits_g=soft_open_g, distill_alpha=0.75,
        swa_last_k=4, tag=f"Gen{gn}-Fast-Open",
    )

    # Save ALL final JSON bundles!
    (out_dir / f"gen{gn}_mid_ba_ens5.json").write_text(json.dumps({"models": ba_m_cfgs[:5]}), encoding="utf-8")
    (out_dir / f"gen{gn}_open_ba_ens5.json").write_text(json.dumps({"models": ba_o_cfgs[:5]}), encoding="utf-8")
    if len(ba_m_cfgs) >= 7:
        (out_dir / f"gen{gn}_mid_ba_ens7.json").write_text(json.dumps({"models": ba_m_cfgs[:7]}), encoding="utf-8")
        (out_dir / f"gen{gn}_open_ba_ens7.json").write_text(json.dumps({"models": ba_o_cfgs[:7]}), encoding="utf-8")
    (out_dir / f"gen{gn}_mid_distill_single.json").write_text(json.dumps(ba_m_cfgs[0]), encoding="utf-8")
    (out_dir / f"gen{gn}_open_distill_single.json").write_text(json.dumps(ba_o_cfgs[0]), encoding="utf-8")
    (out_dir / f"gen{gn}_mid_distill_fast.json").write_text(json.dumps(fast_m_cfg), encoding="utf-8")
    (out_dir / f"gen{gn}_open_distill_fast.json").write_text(json.dumps(fast_o_cfg), encoding="utf-8")

    del X0_o_g, X1_o_g, yw_o_g, yv_o_g, g_o_g, sw_o_g, soft_open_g
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()

    ba_m5_rn = [load_rn_single(c) for c in ba_m_cfgs[:5]]
    ba_o5_rn = [load_rn_single(c) for c in ba_o_cfgs[:5]]
    ba_m7_rn = [load_rn_single(c) for c in ba_m_cfgs]
    ba_o7_rn = [load_rn_single(c) for c in ba_o_cfgs]
    ds_m_rn = [load_rn_single(fast_m_cfg)]
    ds_o_rn = [load_rn_single(fast_o_cfg)]

    tac_cand = dict(
        cand_eval_opening_roads=True,
        cand_opening_roads_p3=args.opening_roads_p3,
        cand_tactical_endturn_fix=args.tactical_endturn_fix,
        cand_steal_bonus=steal_bonus,
        cand_preroll_knight_thresh=preroll_knight_thresh,
    )
    tac_both = {
        **tac_cand,
        "opp_eval_opening_roads": True,
        "opp_opening_roads_p3": args.opening_roads_p3,
        "opp_tactical_endturn_fix": args.tactical_endturn_fix,
        "opp_steal_bonus": steal_bonus,
        "opp_preroll_knight_thresh": preroll_knight_thresh,
    }

    # =========================================================================
    # PHASE 5: Weight & Size Sweep + Untouched 4,000-Game Rust Holdouts
    # =========================================================================
    print(f"\n=== PHASE 5: Gen-{gn} Weight & Ensemble Sweep vs {pp}-Fast-Single ===", flush=True)
    sweep_cands = [
        (f"Gen{gn}-BA-Ens5 ({prev_w[0]:.2f},{prev_w[1]:.1f})+(0,{prev_w[3]:.0f})", ba_m5_rn, ba_o5_rn, prev_w),
        (f"Gen{gn}-BA-Ens5 (0.8,26)+(0,22)", ba_m5_rn, ba_o5_rn, (0.8, 26.0, 0.0, 22.0)),
    ]
    if len(ba_m7_rn) > 5:
        sweep_cands.append((f"Gen{gn}-BA-Ens{len(ba_m7_rn)} ({prev_w[0]:.2f},{prev_w[1]:.1f})+(0,{prev_w[3]:.0f})", ba_m7_rn, ba_o7_rn, prev_w))
        sweep_cands.append((f"Gen{gn}-BA-Ens{len(ba_m7_rn)} (0.8,26)+(0,22)", ba_m7_rn, ba_o7_rn, (0.8, 26.0, 0.0, 22.0)))

    sweep_res = []
    for label, cm, co, sw_c in sweep_cands:
        r = eval_m(
            label, mid_p, open_p, cm, co, sw_c, prev_s_m, prev_s_o, prev_w,
            1000, rn_id * 1_000_000 + 800_001, extra_kw=tac_both,
        )
        sweep_res.append({"w": list(sw_c), **r})

    best_sw = max(sweep_res, key=lambda r: (r["win_rate"], r["vp_diff"]))
    best_w = tuple(best_sw["w"])
    use_ba7 = f"BA-Ens{len(ba_m7_rn)}" in best_sw["label"] and len(ba_m7_rn) > 5
    champ_m = ba_m7_rn if use_ba7 else ba_m5_rn
    champ_o = ba_o7_rn if use_ba7 else ba_o5_rn
    champ_tag = f"Gen{gn}-BA-Ens{len(ba_m7_rn)}" if use_ba7 else f"Gen{gn}-BA-Ens5"

    bw, md = args.beam_width, args.max_depth
    print(f"\n--- {champ_tag} Untouched 4,000-Game Holdouts (w={best_w}, B{bw}x{md}) ---", flush=True)
    ho_prev = eval_m(
        f"[Holdout] {champ_tag} vs {pp}-Champ (fair)", mid_p, open_p, champ_m, champ_o, best_w,
        prev_e_m, prev_e_o, prev_w, 2000, rn_id * 1_000_000 + 900_001, extra_kw=tac_both,
    )
    ho_pv2 = eval_m(
        f"[Holdout] {champ_tag}(B{bw}x{md}) vs Rust P V2", mid_p, open_p, champ_m, champ_o, best_w,
        None, None, (1.0, 0.0, 1.0, 0.0), 2000, rn_id * 1_000_000 + 930_001,
        opp_params=default_p, opp_open_params=default_p,
        extra_kw={**tac_cand, "cand_beam_width": bw, "cand_max_depth": md},
    )
    if args.skip_extra_holdouts:
        ho_g7, ho_v2, ho_ds_vs_champ = None, None, None
    else:
        ho_g7 = eval_m(
            f"[Holdout] {champ_tag}(B{bw}x{md}) vs Gen7-Ens7", mid_p, open_p, champ_m, champ_o, best_w,
            g7_e_m, g7_e_o, GEN7_W, 2000, rn_id * 1_000_000 + 910_001,
            opp_params=base_mid_p, opp_open_params=base_open_p,
            extra_kw={**tac_cand, "cand_beam_width": bw, "cand_max_depth": md},
        )
        ho_v2 = eval_m(
            f"[Holdout] {champ_tag}(B{bw}x{md}) vs RN-v2", mid_p, open_p, champ_m, champ_o, best_w,
            rnv2_m, rnv2_o, RN_V2_W, 2000, rn_id * 1_000_000 + 920_001,
            opp_params=base_mid_p, opp_open_params=base_open_p,
            extra_kw={**tac_cand, "cand_beam_width": bw, "cand_max_depth": md},
        )
        ho_ds_vs_champ = eval_m(
            f"[Holdout] Gen{gn}-Fast vs {champ_tag}", mid_p, open_p, ds_m_rn, ds_o_rn, best_w,
            champ_m, champ_o, best_w, 2000, rn_id * 1_000_000 + 940_001, extra_kw=tac_both,
        )

    summary = {
        "gen": gn, "run": rn_id, "champ_tag": champ_tag, "best_weights": list(best_w),
        "tactical_endturn_fix": args.tactical_endturn_fix, "opening_roads_p3": args.opening_roads_p3,
        "params_json": args.params_json or "spsa_leaf_params_v1.json",
        "ens_mid_metrics": mid_mets, "ens_open_metrics": open_mets,
        "ba_mid_metrics": ba_m_mets, "ba_open_metrics": ba_o_mets,
        "fast_mid_metric": fast_m_met, "fast_open_metric": fast_o_met,
        "sweep": sweep_res,
        "holdouts": {
            "vs_prev_fair": ho_prev, "vs_gen7_b24x6": ho_g7, "vs_rn_v2_b24x6": ho_v2,
            "vs_pv2_b24x6": ho_pv2, "single_vs_champ": ho_ds_vs_champ,
        },
    }
    (out_dir / f"run{rn_id}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Summary saved to {out_dir / f'run{rn_id}_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

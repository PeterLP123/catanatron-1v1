"""Run 83 (Gen-12): Standalone Post-Fix 224f Two-Wave Self-Play + SWA-4 Born-Again Distillation.

Bootstraps directly from the bundled Run 80 `RN` v4 `.json.gz` champion weights on the
repaired post-fix `catan_rs` engine (fixed cut longest-road scoring + fixed Road Building
legality + `tactical_endturn_fix=True` + `eval_opening_roads=True` + `SPSA-v2`):

- Wave 1 (`Gen-12A`): collects pure post-fix self-play games from bundled `RN` v4 (`Fast` +
  `BA-Ens5`), trains `Ens7` -> SWA-4 `BA-Ens5` + `Distill-Fast`, and evaluates vs Run 80.
- Wave 2 (`Gen-12B`): collects on-policy `Gen-12A` games, pools Wave 1 + Wave 2 (upweighting
  Wave 2), trains a 10-model Super-Teacher (`Ens10`, up to `768x320`) -> SWA-4 `BA-Ens5` +
  `BA-Ens7` + `Distill-Fast`, runs untouched 4,000-game Rust holdouts vs Run 80 `RN` v4,
  Run 73 `RN` v2, and Rust `P` V2, and exports ready-to-bundle `.json.gz` weights.

Supports `--smoke` for fast local CPU/Mac end-to-end verification before spinning up RunPod.
"""

from __future__ import annotations

import argparse
import gc
import gzip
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
    IN_DIM_V4,
    PLAYERS_DIR,
    RN_V2_W,
    PhaseResNnueMLP,
    elo_from_wr,
    eval_m,
    export_folded_v4,
    load_rn_single,
)


def load_rn_bundle(path: Path) -> list[catan_rs.RustNnue]:
    """Load either `.json` or `.json.gz` single/ensemble Rust NNUE weights."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
    models = payload["models"] if isinstance(payload, dict) and "models" in payload else [payload]
    return [load_rn_single(m) for m in models]


def save_json_gz(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(payload, f, separators=(",", ":"))


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def clear_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    gc.collect()


def paired_z_and_p(pairs_w: int, pairs_l: int) -> tuple[float, float]:
    tot = pairs_w + pairs_l
    if tot <= 0:
        return 0.0, 1.0
    z = (pairs_w - pairs_l) / math.sqrt(tot)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return z, p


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
    beam_width: int = 12,
    max_depth: int = 4,
    samples_per_game: int = 12,
    eval_opening_roads: bool = True,
    tactical_endturn_fix: bool = True,
    steal_bonus: float = 1.3384,
    preroll_knight_thresh: float = 0.7552,
) -> None:
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / max(shard_size, 1)))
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
                mid_p,
                open_p,
                mid_nnue,
                open_nnue,
                w[0],
                w[1],
                w[2],
                w[3],
                num_games=g_this,
                seed=base_seed + done * 131,
                beam_width=beam_width,
                max_depth=max_depth,
                open_eps=0.15,
                mid_eps=0.10,
                samples_per_game=samples_per_game,
                steal_bonus=steal_bonus,
                preroll_knight_thresh=preroll_knight_thresh,
                eval_opening_roads=eval_opening_roads,
                opening_roads_p3=False,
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
    beam_width: int = 12,
    max_depth: int = 4,
    onpolicy_prob: float = 0.55,
    eval_opening_roads: bool = True,
    tactical_endturn_fix: bool = True,
    steal_bonus: float = 1.3384,
    preroll_knight_thresh: float = 0.7552,
) -> None:
    shards_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, math.ceil(total_games / max(shard_size, 1)))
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
                mid_p,
                open_p,
                mid_nnue,
                w[0],
                w[1],
                num_games=g_this,
                seed=base_seed + done * 137,
                beam_width=beam_width,
                max_depth=max_depth,
                top_k_open=10,
                open_nnue=open_nnue,
                open_spsa_weight=w[2],
                open_nnue_weight=w[3],
                onpolicy_prob=onpolicy_prob,
                steal_bonus=steal_bonus,
                preroll_knight_thresh=preroll_knight_thresh,
                eval_opening_roads=eval_opening_roads,
                opening_roads_p3=False,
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


def stream_mid_pool(
    wave_dirs_and_weights: list[tuple[Path, float, float]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t0 = time.time()
    meta: list[tuple[Path, float, int, int]] = []
    total_rows = 0
    for g_idx, (wdir, w_single, w_ens) in enumerate(wave_dirs_and_weights):
        sdir = wdir / "shards"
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
        print(f"  [Pool-Mid] {wdir.name}: {n_g:,} rows (w_single={w_single}, w_ens={w_ens})", flush=True)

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
    sync_device(device)
    extra = f" | VRAM={torch.cuda.memory_allocated(device) / (1024 ** 3):.2f} GB" if device.type == "cuda" else ""
    print(f"  [Pool-Mid -> {device}] Streamed {total_rows:,} rows in {time.time()-t0:.1f}s{extra}", flush=True)
    return X_g, yw_g, yv_g, vs_g, aux_g, gids_g, sw_g


def stream_open_pool(
    wave_dirs_and_weights: list[tuple[Path, float, float]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t0 = time.time()
    meta: list[tuple[Path, float, int, int]] = []
    total_games = 0
    for g_idx, (wdir, w_single, w_ens) in enumerate(wave_dirs_and_weights):
        sdir = wdir / "shards"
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
        print(f"  [Pool-Open] {wdir.name}: {n_g:,} games (w_single={w_single}, w_ens={w_ens})", flush=True)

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
    sync_device(device)
    extra = f" | VRAM={torch.cuda.memory_allocated(device) / (1024 ** 3):.2f} GB" if device.type == "cuda" else ""
    print(f"  [Pool-Open -> {device}] Streamed {total_games:,} games in {time.time()-t0:.1f}s{extra}", flush=True)
    return X0_g, X1_g, yw_g, yv_g, gids_g, sw_g


@torch.no_grad()
def roc_auc_tensor(y_true: torch.Tensor, y_score: torch.Tensor) -> float:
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
def compute_stats_tensor(X_g: torch.Tensor, idx: torch.Tensor, chunk: int = 500_000) -> tuple[torch.Tensor, torch.Tensor]:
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
def eval_folded_tensor(cfgs: list[dict[str, Any]], X_g: torch.Tensor, batch_size: int = 131072) -> torch.Tensor:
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


def train_mid_model(
    X_g: torch.Tensor,
    yw_g: torch.Tensor,
    yv_g: torch.Tensor,
    vs_g: torch.Tensor,
    aux_g: torch.Tensor,
    gids_g: torch.Tensor,
    sw_g: torch.Tensor,
    *,
    h1: int,
    h2: int,
    use_aux: bool = True,
    search_blend: float = 0.20,
    dropout: float = 0.14,
    wd: float = 6e-4,
    lr: float = 1.35e-3,
    epochs: int = 22,
    batch_size: int = 8192,
    n_folds: int = 7,
    val_mod: int = 0,
    seed: int = 8301,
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
    if tr_idx.numel() == 0 or va_idx.numel() == 0:
        split = max(1, int(0.85 * X_g.shape[0]))
        tr_idx = torch.arange(0, split, device=device)
        va_idx = torch.arange(split, X_g.shape[0], device=device)

    mean_g, raw_std_g = compute_stats_tensor(X_g, tr_idx)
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=5e-5)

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
        va_auc = roc_auc_tensor(yw_va, va_l)
        if has_hi:
            hi_bce = float(F.binary_cross_entropy_with_logits(va_l[hi_mask], yw_va[hi_mask]).item())
            hi_auc = roc_auc_tensor(yw_va[hi_mask], va_l[hi_mask])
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
        if ep in (1, max(1, epochs // 2), epochs):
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

    assert best_state is not None
    model.load_state_dict(best_state)
    cfg = export_folded_v4(model, mean_g.cpu().numpy(), raw_std_g.cpu().numpy())
    rn = load_rn_single(cfg)
    n_chk = min(256, n_va)
    raw_va = X_g[va_idx[:n_chk]].cpu().numpy()
    with torch.no_grad():
        py_l = model((X_g[va_idx[:n_chk]] - mean_g) * inv_std_g)[0].cpu().numpy()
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
        "h1": h1,
        "h2": h2,
        "seed": seed,
        "val_mod": val_mod,
        "used_swa": used_swa,
        "val_bce": best_bce,
        "val_auc": best_auc,
        "hi_bce": best_hi_bce,
        "hi_auc": best_hi_auc,
        "parity_err": err,
    }


def train_open_model(
    X0_g: torch.Tensor,
    X1_g: torch.Tensor,
    yw_g: torch.Tensor,
    yv_g: torch.Tensor,
    gids_g: torch.Tensor,
    sw_g: torch.Tensor,
    *,
    h1: int,
    h2: int,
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
    if tr_idx.numel() == 0 or va_idx.numel() == 0:
        split = max(1, int(0.85 * X0_g.shape[0]))
        tr_idx = torch.arange(0, split, device=device)
        va_idx = torch.arange(split, X0_g.shape[0], device=device)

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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=3e-5)

    n_tr = int(tr_idx.numel())
    n_va = int(va_idx.numel())
    best_bce, best_auc, best_state = 1e9, 0.0, None
    swa_states: list[dict[str, torch.Tensor]] = []
    t0 = time.time()

    @torch.no_grad()
    def eval_va() -> tuple[float, float]:
        model.eval()
        va_l = 0.5 * (model(X0_va)[0] - model(X1_va)[0])
        va_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
        va_auc = roc_auc_tensor(yw_va, va_l)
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
        if ep in (1, max(1, epochs // 2), epochs):
            print(
                f"  [{tag} {h1}x{h2} s{seed} f{val_mod}] ep {ep:2d}/{epochs}: "
                f"bce={va_bce:.4f} auc={va_auc:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    used_swa = False
    if len(swa_states) >= 2:
        swa_sd = avg_state_dicts(swa_states)
        model.load_state_dict(swa_sd)
        s_bce, s_auc = eval_va()
        if s_bce < best_bce:
            best_bce, best_auc = s_bce, s_auc
            best_state = swa_sd
            used_swa = True

    assert best_state is not None
    model.load_state_dict(best_state)
    cfg = export_folded_v4(model, mean_g.cpu().numpy(), raw_std_g.cpu().numpy())
    rn = load_rn_single(cfg)
    n_chk = min(128, n_va)
    raw0 = X0_g[va_idx[:n_chk]].cpu().numpy()
    raw1 = X1_g[va_idx[:n_chk]].cpu().numpy()
    with torch.no_grad():
        py_l = (0.5 * (model(X0_va[:n_chk])[0] - model(X1_va[:n_chk])[0])).cpu().numpy()
    rs_l = np.array(
        [0.5 * (rn.eval_features(r0.tolist()) - rn.eval_features(r1.tolist())) for r0, r1 in zip(raw0, raw1)],
        dtype=np.float32,
    )
    err = float(np.max(np.abs(py_l - rs_l)))
    assert err < 1e-4, f"Open parity err: {err}"
    print(
        f"  [{tag} s{seed} parity] max |py-rust|={err:.2e} | best bce={best_bce:.4f} auc={best_auc:.4f} swa={used_swa}",
        flush=True,
    )

    del tr_idx, va_idx, X0_va, X1_va, target_all, model, opt, swa_states
    return cfg, {
        "h1": h1,
        "h2": h2,
        "seed": seed,
        "val_mod": val_mod,
        "used_swa": used_swa,
        "val_bce": best_bce,
        "val_auc": best_auc,
        "parity_err": err,
    }


def run_wave(
    *,
    wave_idx: int,
    wave_dir: Path,
    pool_spec: list[tuple[Path, float, float]],
    gen_fast_m: list[catan_rs.RustNnue],
    gen_fast_o: list[catan_rs.RustNnue],
    gen_ens_m: list[catan_rs.RustNnue],
    gen_ens_o: list[catan_rs.RustNnue],
    mid_p: list[float],
    open_p: list[float],
    ref_w: tuple[float, float, float, float],
    steal_bonus: float,
    preroll_knight_thresh: float,
    mid_fast_games: int,
    mid_ens_games: int,
    open_fast_games: int,
    open_ens_games: int,
    shard_size_mid: int,
    shard_size_open: int,
    ens_size: int,
    ba_ens_size: int,
    mid_epochs: int,
    open_epochs: int,
    batch_size_mid: int,
    batch_size_open: int,
    n_folds: int,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    tag = f"gen12w{wave_idx}"
    shards_dir = wave_dir / "shards"
    mcache = wave_dir / "models_cache"
    wave_dir.mkdir(parents=True, exist_ok=True)
    mcache.mkdir(parents=True, exist_ok=True)
    seed_base = 830_000_000 + wave_idx * 10_000_000

    print(f"\n================ WAVE {wave_idx} ({tag}): Self-Play Data Collection ================", flush=True)
    collect_mid_disk_v4(
        shards_dir,
        f"{tag}_mid_fast",
        mid_fast_games,
        shard_size_mid,
        seed_base + 100_001,
        0,
        mid_p,
        open_p,
        gen_fast_m,
        gen_fast_o,
        ref_w,
        beam_width=12,
        max_depth=4,
        steal_bonus=steal_bonus,
        preroll_knight_thresh=preroll_knight_thresh,
    )
    collect_mid_disk_v4(
        shards_dir,
        f"{tag}_mid_ens",
        mid_ens_games,
        max(1, shard_size_mid // 4),
        seed_base + 200_001,
        1_000_000,
        mid_p,
        open_p,
        gen_ens_m,
        gen_ens_o,
        ref_w,
        beam_width=10,
        max_depth=4,
        steal_bonus=steal_bonus,
        preroll_knight_thresh=preroll_knight_thresh,
    )
    collect_open_disk_v4(
        shards_dir,
        f"{tag}_open_fast",
        open_fast_games,
        shard_size_open,
        seed_base + 300_001,
        2_000_000,
        mid_p,
        open_p,
        gen_fast_m,
        gen_fast_o,
        ref_w,
        beam_width=12,
        max_depth=4,
        steal_bonus=steal_bonus,
        preroll_knight_thresh=preroll_knight_thresh,
    )
    collect_open_disk_v4(
        shards_dir,
        f"{tag}_open_ens",
        open_ens_games,
        max(1, shard_size_open // 4),
        seed_base + 400_001,
        3_000_000,
        mid_p,
        open_p,
        gen_ens_m,
        gen_ens_o,
        ref_w,
        beam_width=10,
        max_depth=4,
        steal_bonus=steal_bonus,
        preroll_knight_thresh=preroll_knight_thresh,
    )

    print(f"\n================ WAVE {wave_idx} ({tag}): Midgame Ens{ens_size} -> BA-Ens{ba_ens_size} ================", flush=True)
    X_m, yw_m, yv_m, vs_m, aux_m, g_m, sw_m = stream_mid_pool(pool_spec, device)

    base_s = 8300 + wave_idx * 100
    all_mid_shapes = (
        [(128, 64, base_s + 1, 0), (128, 64, base_s + 2, 1)]
        if smoke
        else [
            (640, 256, base_s + 1, 0),
            (576, 256, base_s + 2, 1),
            (640, 192, base_s + 3, 2),
            (704, 256, base_s + 4, 3),
            (512, 256, base_s + 5, 4),
            (640, 256, base_s + 6, 5),
            (576, 192, base_s + 7, 6),
            (768, 256, base_s + 8, 1),
            (704, 288, base_s + 9, 3),
            (768, 320, base_s + 10, 5),
        ]
    )[:ens_size]

    mid_cfgs, mid_mets = [], []
    for h1, h2, sd, fm in all_mid_shapes:
        cp = mcache / f"ens_mid_s{sd}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            mid_cfgs.append(d["cfg"])
            mid_mets.append(d["met"])
            print(f"  [{tag}-Ens-Mid] cached {cp.name} (bce={d['met']['val_bce']:.4f})", flush=True)
            continue
        c, m = train_mid_model(
            X_m, yw_m, yv_m, vs_m, aux_m, g_m, sw_m,
            h1=h1, h2=h2, use_aux=True, search_blend=0.18, dropout=0.14, wd=6e-4, lr=1.35e-3,
            epochs=mid_epochs, batch_size=batch_size_mid, n_folds=n_folds, val_mod=fm % n_folds,
            seed=sd, swa_last_k=4 if mid_epochs >= 6 else 2, tag=f"{tag}-Ens-Mid",
        )
        cp.write_text(json.dumps({"cfg": c, "met": m}), encoding="utf-8")
        mid_cfgs.append(c)
        mid_mets.append(m)

    soft_mid_g = eval_folded_tensor(mid_cfgs, X_m)

    ba_mid_shapes = (
        [(128, 64, base_s + 31, 0), (128, 64, base_s + 32, 1)]
        if smoke
        else [
            (640, 256, base_s + 31, 0),
            (576, 256, base_s + 32, 1),
            (704, 256, base_s + 33, 2),
            (640, 192, base_s + 34, 3),
            (512, 256, base_s + 35, 4),
            (704, 288, base_s + 36, 5),
            (768, 256, base_s + 37, 6),
        ]
    )[:ba_ens_size]

    ba_m_cfgs, ba_m_mets = [], []
    for h1, h2, sd, fm in ba_mid_shapes:
        cp = mcache / f"ba_mid_s{sd}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            ba_m_cfgs.append(d["cfg"])
            ba_m_mets.append(d["met"])
            print(f"  [{tag}-BA-Mid] cached {cp.name} (bce={d['met']['val_bce']:.4f})", flush=True)
            continue
        c, m = train_mid_model(
            X_m, yw_m, yv_m, vs_m, aux_m, g_m, sw_m,
            h1=h1, h2=h2, use_aux=True, search_blend=0.0, dropout=0.07, wd=3e-4, lr=1.35e-3,
            epochs=mid_epochs + (2 if not smoke else 0), batch_size=batch_size_mid, n_folds=n_folds,
            val_mod=fm % n_folds, seed=sd, soft_logits_g=soft_mid_g, distill_alpha=0.72,
            swa_last_k=4 if mid_epochs >= 6 else 2, tag=f"{tag}-BA-Mid",
        )
        cp.write_text(json.dumps({"cfg": c, "met": m}), encoding="utf-8")
        ba_m_cfgs.append(c)
        ba_m_mets.append(m)

    fast_cp = mcache / f"fast_mid_s{base_s + 91}.json"
    if fast_cp.exists():
        d = json.loads(fast_cp.read_text(encoding="utf-8"))
        fast_m_cfg, fast_m_met = d["cfg"], d["met"]
    else:
        fh1, fh2 = (96, 48) if smoke else (512, 192)
        fast_m_cfg, fast_m_met = train_mid_model(
            X_m, yw_m, yv_m, vs_m, aux_m, g_m, sw_m,
            h1=fh1, h2=fh2, use_aux=True, search_blend=0.0, dropout=0.05, wd=2.5e-4, lr=1.45e-3,
            epochs=mid_epochs + (4 if not smoke else 0), batch_size=batch_size_mid, n_folds=n_folds,
            val_mod=0, seed=base_s + 91, soft_logits_g=soft_mid_g, distill_alpha=0.75,
            swa_last_k=4 if mid_epochs >= 6 else 2, tag=f"{tag}-Fast-Mid",
        )
        fast_cp.write_text(json.dumps({"cfg": fast_m_cfg, "met": fast_m_met}), encoding="utf-8")

    del X_m, yw_m, yv_m, vs_m, aux_m, g_m, sw_m, soft_mid_g
    clear_device_cache(device)

    print(f"\n================ WAVE {wave_idx} ({tag}): Opening Ens{ens_size} -> BA-Ens{ba_ens_size} ================", flush=True)
    X0_o, X1_o, yw_o, yv_o, g_o, sw_o = stream_open_pool(pool_spec, device)

    all_open_shapes = (
        [(96, 48, base_s + 51, 0), (96, 48, base_s + 52, 1)]
        if smoke
        else [
            (512, 128, base_s + 51, 0),
            (448, 128, base_s + 52, 1),
            (512, 96, base_s + 53, 2),
            (576, 128, base_s + 54, 3),
            (384, 160, base_s + 55, 4),
            (512, 128, base_s + 56, 5),
            (448, 96, base_s + 57, 6),
            (576, 160, base_s + 58, 1),
            (512, 160, base_s + 59, 3),
            (640, 128, base_s + 60, 5),
        ]
    )[:ens_size]

    open_cfgs, open_mets = [], []
    for h1, h2, sd, fm in all_open_shapes:
        cp = mcache / f"ens_open_s{sd}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            open_cfgs.append(d["cfg"])
            open_mets.append(d["met"])
            continue
        c, m = train_open_model(
            X0_o, X1_o, yw_o, yv_o, g_o, sw_o,
            h1=h1, h2=h2, dropout=0.22, wd=1.5e-3, lr=8e-4, epochs=open_epochs,
            batch_size=batch_size_open, n_folds=n_folds, val_mod=fm % n_folds,
            seed=sd, swa_last_k=4 if open_epochs >= 6 else 2, tag=f"{tag}-Ens-Open",
        )
        cp.write_text(json.dumps({"cfg": c, "met": m}), encoding="utf-8")
        open_cfgs.append(c)
        open_mets.append(m)

    soft_open_g = 0.5 * (eval_folded_tensor(open_cfgs, X0_o) - eval_folded_tensor(open_cfgs, X1_o))

    ba_open_shapes = (
        [(96, 48, base_s + 71, 0), (96, 48, base_s + 72, 1)]
        if smoke
        else [
            (512, 128, base_s + 71, 0),
            (448, 128, base_s + 72, 1),
            (576, 128, base_s + 73, 2),
            (512, 96, base_s + 74, 3),
            (384, 160, base_s + 75, 4),
            (576, 160, base_s + 76, 5),
            (512, 160, base_s + 77, 6),
        ]
    )[:ba_ens_size]

    ba_o_cfgs, ba_o_mets = [], []
    for h1, h2, sd, fm in ba_open_shapes:
        cp = mcache / f"ba_open_s{sd}.json"
        if cp.exists():
            d = json.loads(cp.read_text(encoding="utf-8"))
            ba_o_cfgs.append(d["cfg"])
            ba_o_mets.append(d["met"])
            continue
        c, m = train_open_model(
            X0_o, X1_o, yw_o, yv_o, g_o, sw_o,
            h1=h1, h2=h2, dropout=0.10, wd=5e-4, lr=9e-4, epochs=open_epochs + (2 if not smoke else 0),
            batch_size=batch_size_open, n_folds=n_folds, val_mod=fm % n_folds,
            seed=sd, soft_logits_g=soft_open_g, distill_alpha=0.72,
            swa_last_k=4 if open_epochs >= 6 else 2, tag=f"{tag}-BA-Open",
        )
        cp.write_text(json.dumps({"cfg": c, "met": m}), encoding="utf-8")
        ba_o_cfgs.append(c)
        ba_o_mets.append(m)

    fast_o_cp = mcache / f"fast_open_s{base_s + 92}.json"
    if fast_o_cp.exists():
        d = json.loads(fast_o_cp.read_text(encoding="utf-8"))
        fast_o_cfg, fast_o_met = d["cfg"], d["met"]
    else:
        foh1, foh2 = (96, 48) if smoke else (384, 128)
        fast_o_cfg, fast_o_met = train_open_model(
            X0_o, X1_o, yw_o, yv_o, g_o, sw_o,
            h1=foh1, h2=foh2, dropout=0.08, wd=4e-4, lr=1.0e-3,
            epochs=open_epochs + (4 if not smoke else 0), batch_size=batch_size_open,
            n_folds=n_folds, val_mod=0, seed=base_s + 92, soft_logits_g=soft_open_g,
            distill_alpha=0.75, swa_last_k=4 if open_epochs >= 6 else 2, tag=f"{tag}-Fast-Open",
        )
        fast_o_cp.write_text(json.dumps({"cfg": fast_o_cfg, "met": fast_o_met}), encoding="utf-8")

    del X0_o, X1_o, yw_o, yv_o, g_o, sw_o, soft_open_g
    clear_device_cache(device)

    bundle_dir = wave_dir / "bundle"
    save_json_gz(bundle_dir / "nnue_mid_v5_ba_ens5.json.gz", {"models": ba_m_cfgs[:5]})
    save_json_gz(bundle_dir / "nnue_open_v5_ba_ens5.json.gz", {"models": ba_o_cfgs[:5]})
    save_json_gz(bundle_dir / "nnue_mid_v5_fast.json.gz", fast_m_cfg)
    save_json_gz(bundle_dir / "nnue_open_v5_fast.json.gz", fast_o_cfg)
    if len(ba_m_cfgs) >= 7:
        save_json_gz(bundle_dir / "nnue_mid_v5_ba_ens7.json.gz", {"models": ba_m_cfgs[:7]})
        save_json_gz(bundle_dir / "nnue_open_v5_ba_ens7.json.gz", {"models": ba_o_cfgs[:7]})

    return {
        "wave": wave_idx,
        "bundle_dir": str(bundle_dir),
        "ba_m_cfgs": ba_m_cfgs,
        "ba_o_cfgs": ba_o_cfgs,
        "fast_m_cfg": fast_m_cfg,
        "fast_o_cfg": fast_o_cfg,
        "ens_mid_mets": mid_mets,
        "ens_open_mets": open_mets,
        "ba_mid_mets": ba_m_mets,
        "ba_open_mets": ba_o_mets,
        "fast_mid_met": fast_m_met,
        "fast_open_met": fast_o_met,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=str, default="/workspace/runs/83-rust-nnue-v5-gen12")
    ap.add_argument("--waves", type=int, default=2, choices=(1, 2))
    ap.add_argument("--mid-fast-games", type=int, default=240_000)
    ap.add_argument("--mid-ens-games", type=int, default=40_000)
    ap.add_argument("--open-fast-games", type=int, default=180_000)
    ap.add_argument("--open-ens-games", type=int, default=20_000)
    ap.add_argument("--holdout-pairs", type=int, default=2000, help="2000 pairs = 4000 mirrored games")
    ap.add_argument("--beam-width", type=int, default=24)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="Fast local end-to-end smoke test (~1-2 min on CPU)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"=== Run 83 (Gen-12 Post-Fix Standalone) | waves={args.waves} | smoke={args.smoke} "
        f"| device={device} ({gpu_name}) | RAYON={os.environ.get('RAYON_NUM_THREADS', 'auto')} ===",
        flush=True,
    )

    spsa_v2 = json.loads((PLAYERS_DIR / "spsa_leaf_params_v2_hybrid.json").read_text(encoding="utf-8"))
    spsa_v1 = json.loads((PLAYERS_DIR / "spsa_leaf_params_v1.json").read_text(encoding="utf-8"))
    mid_p = [float(x) for x in spsa_v2["mid_params"]]
    open_p = [float(x) for x in spsa_v2["open_params"]]
    steal_bonus = float(spsa_v2["steal_bonus"])
    preroll_knight_thresh = float(spsa_v2["preroll_knight_thresh"])
    ref_w = (float(spsa_v2["spsa_w"]), float(spsa_v2["nnue_w"]), 0.0, 22.0)

    v1_mid_p = [float(x) for x in spsa_v1["mid_params"]]
    v1_open_p = [float(x) for x in spsa_v1["open_params"]]
    default_p = list(catan_rs.default_leaf_params())

    # Bootstrap directly from bundled Run 80 RN v4 weights (zero old /workspace dependency).
    r80_ens_m = load_rn_bundle(PLAYERS_DIR / "nnue_mid_v4_ba_ens5.json.gz")
    r80_ens_o = load_rn_bundle(PLAYERS_DIR / "nnue_open_v4_ba_ens5.json.gz")
    r80_fast_m = load_rn_bundle(PLAYERS_DIR / "nnue_mid_v4_fast.json.gz")
    r80_fast_o = load_rn_bundle(PLAYERS_DIR / "nnue_open_v4_fast.json.gz")
    r73_v2_m = load_rn_bundle(PLAYERS_DIR / "nnue_mid_v2_ens5.json")
    r73_v2_o = load_rn_bundle(PLAYERS_DIR / "nnue_open_v2_ens5.json")

    if args.smoke:
        mid_fg, mid_eg, open_fg, open_eg = 40, 12, 32, 12
        sh_m, sh_o = 20, 16
        w1_ens, w1_ba = 2, 2
        w2_ens, w2_ba = 2, 2
        m_ep, o_ep = 3, 3
        bs_m, bs_o, n_folds = 128, 64, 4
        ho_pairs = 20
        bw, md = 10, 4
    else:
        mid_fg, mid_eg = args.mid_fast_games, args.mid_ens_games
        open_fg, open_eg = args.open_fast_games, args.open_ens_games
        sh_m, sh_o = 20_000, 20_000
        w1_ens, w1_ba = 7, 5
        w2_ens, w2_ba = 10, 7
        m_ep, o_ep = 22, 24
        bs_m, bs_o, n_folds = 8192, 4096, 7
        ho_pairs = args.holdout_pairs
        bw, md = args.beam_width, args.max_depth

    tac_cand = dict(
        cand_eval_opening_roads=True,
        cand_tactical_endturn_fix=True,
        cand_steal_bonus=steal_bonus,
        cand_preroll_knight_thresh=preroll_knight_thresh,
        cand_beam_width=bw,
        cand_max_depth=md,
    )
    tac_both = {
        **tac_cand,
        "opp_eval_opening_roads": True,
        "opp_tactical_endturn_fix": True,
        "opp_steal_bonus": steal_bonus,
        "opp_preroll_knight_thresh": preroll_knight_thresh,
        "opp_beam_width": bw,
        "opp_max_depth": md,
    }

    w1_dir = out_dir / "wave1_gen12a"
    w1 = run_wave(
        wave_idx=1,
        wave_dir=w1_dir,
        pool_spec=[(w1_dir, 1.0, 1.8)],
        gen_fast_m=r80_fast_m,
        gen_fast_o=r80_fast_o,
        gen_ens_m=r80_ens_m,
        gen_ens_o=r80_ens_o,
        mid_p=mid_p,
        open_p=open_p,
        ref_w=ref_w,
        steal_bonus=steal_bonus,
        preroll_knight_thresh=preroll_knight_thresh,
        mid_fast_games=mid_fg,
        mid_ens_games=mid_eg,
        open_fast_games=open_fg,
        open_ens_games=open_eg,
        shard_size_mid=sh_m,
        shard_size_open=sh_o,
        ens_size=w1_ens,
        ba_ens_size=w1_ba,
        mid_epochs=m_ep,
        open_epochs=o_ep,
        batch_size_mid=bs_m,
        batch_size_open=bs_o,
        n_folds=n_folds,
        device=device,
        smoke=args.smoke,
    )

    final_w = w1
    if args.waves >= 2:
        w1_fast_m = [load_rn_single(w1["fast_m_cfg"])]
        w1_fast_o = [load_rn_single(w1["fast_o_cfg"])]
        w1_ens_m = [load_rn_single(c) for c in w1["ba_m_cfgs"][:5]]
        w1_ens_o = [load_rn_single(c) for c in w1["ba_o_cfgs"][:5]]

        w2_dir = out_dir / "wave2_gen12b"
        w2 = run_wave(
            wave_idx=2,
            wave_dir=w2_dir,
            pool_spec=[(w1_dir, 1.0, 1.5), (w2_dir, 1.6, 2.5)],
            gen_fast_m=w1_fast_m,
            gen_fast_o=w1_fast_o,
            gen_ens_m=w1_ens_m,
            gen_ens_o=w1_ens_o,
            mid_p=mid_p,
            open_p=open_p,
            ref_w=ref_w,
            steal_bonus=steal_bonus,
            preroll_knight_thresh=preroll_knight_thresh,
            mid_fast_games=mid_fg,
            mid_ens_games=mid_eg,
            open_fast_games=open_fg,
            open_ens_games=open_eg,
            shard_size_mid=sh_m,
            shard_size_open=sh_o,
            ens_size=w2_ens,
            ba_ens_size=w2_ba,
            mid_epochs=m_ep,
            open_epochs=o_ep,
            batch_size_mid=bs_m,
            batch_size_open=bs_o,
            n_folds=n_folds,
            device=device,
            smoke=args.smoke,
        )
        final_w = w2

    print(f"\n================ UNTOUCHED HOLDOUTS ({2 * ho_pairs} mirrored games each, B{bw}x{md}) ================", flush=True)
    champ_m = [load_rn_single(c) for c in final_w["ba_m_cfgs"][:5]]
    champ_o = [load_rn_single(c) for c in final_w["ba_o_cfgs"][:5]]
    fast_m = [load_rn_single(final_w["fast_m_cfg"])]
    fast_o = [load_rn_single(final_w["fast_o_cfg"])]

    holdouts = {}
    holdouts["ba_ens5_vs_run80_rn_v4"] = eval_m(
        "Gen12-BA-Ens5 vs Run80 RN-v4 (fair)",
        mid_p, open_p, champ_m, champ_o, ref_w,
        r80_ens_m, r80_ens_o, ref_w,
        ho_pairs, 83_900_001, extra_kw=tac_both,
    )
    z, p = paired_z_and_p(holdouts["ba_ens5_vs_run80_rn_v4"]["pairs_w"], holdouts["ba_ens5_vs_run80_rn_v4"]["pairs_l"])
    holdouts["ba_ens5_vs_run80_rn_v4"].update({"z": z, "p": p, "elo": elo_from_wr(holdouts["ba_ens5_vs_run80_rn_v4"]["win_rate"])})
    print(f"  -> vs Run80 RN-v4 significance: z={z:+.2f}, p={p:.4g}", flush=True)

    holdouts["fast_vs_run80_fast"] = eval_m(
        "Gen12-Fast vs Run80 RN:fast:fast (fair)",
        mid_p, open_p, fast_m, fast_o, ref_w,
        r80_fast_m, r80_fast_o, ref_w,
        ho_pairs, 83_910_001, extra_kw=tac_both,
    )
    holdouts["ba_ens5_vs_run73_rn_v2"] = eval_m(
        "Gen12-BA-Ens5 vs Run73 RN-v2",
        mid_p, open_p, champ_m, champ_o, ref_w,
        r73_v2_m, r73_v2_o, RN_V2_W,
        ho_pairs, 83_920_001, opp_params=v1_mid_p, opp_open_params=v1_open_p,
        extra_kw=tac_cand,
    )
    holdouts["ba_ens5_vs_rust_p_v2"] = eval_m(
        "Gen12-BA-Ens5 vs Rust P V2",
        mid_p, open_p, champ_m, champ_o, ref_w,
        None, None, (1.0, 0.0, 1.0, 0.0),
        ho_pairs, 83_930_001, opp_params=default_p, opp_open_params=default_p,
        extra_kw=tac_cand,
    )

    summary = {
        "run": 83,
        "gen": 12,
        "waves": args.waves,
        "smoke": args.smoke,
        "ref_weights": list(ref_w),
        "bundle_dir": final_w["bundle_dir"],
        "ens_mid_metrics": final_w["ens_mid_mets"],
        "ens_open_metrics": final_w["ens_open_mets"],
        "ba_mid_metrics": final_w["ba_mid_mets"],
        "ba_open_metrics": final_w["ba_open_mets"],
        "fast_mid_metric": final_w["fast_mid_met"],
        "fast_open_metric": final_w["fast_open_met"],
        "holdouts": holdouts,
    }
    summary_path = out_dir / "run83_gen12_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Bundles in {final_w['bundle_dir']} | Summary in {summary_path}", flush=True)


if __name__ == "__main__":
    main()

"""Run 76: Pure On-Policy 176-Feature Gen-7 Self-Play + 4M-Row Pooled Wide 512x256 Ens7 + Distillation.

1. Collect 180k Gen-7 pure on-policy 176-feature midgame games (150k Gen6-Single + 30k Gen6-Ens5)
   and 120k mixed on-policy/RCT opening games (100k Gen6-Single + 20k Gen6-Ens5, onpolicy_prob=0.50).
2. Pool Gen-6 + Gen-7 -> 3.96M midgame rows (330k games) + 220k paired opening games with
   exponential generational weighting.
3. Fast 4-way ablation on 3.96M rows: 512x192 vs 512x256, with/without Aux (with SB20 + d=0.14-0.15).
4. Train 7-model diverse CV-fold Wide Midgame + Wide Opening Ensemble (Gen7-Ens7) and compare
   Gen7-Ens5 vs Gen7-Ens7 + Beam 16x5 + weight sweep.
5. Super-distill Gen7-Ens7 -> fast single 512x192 Mid + 384x128 Open for Gen-8 data collection
   and fast production play.
6. Untouched 4,000-game mirrored Rust holdouts vs Gen6-Ens5, Gen5-Ens5, RN-v2, RN-v1, Rust P V2.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import catan_rs
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_run75_v3 import (
    GEN5_MID_W,
    GEN5_OPEN_W,
    IN_DIM_V3,
    PLAYERS_DIR,
    RN_V1_MID_W,
    RN_V1_OPEN_W,
    RN_V2_MID_W,
    RN_V2_OPEN_W,
    ResNnueMLP,
    collect_mid_sharded,
    collect_open_sharded,
    elo_from_wr,
    eval_match,
    export_folded_nnue,
    load_rn_list_from_json,
    load_rn_single,
    roc_auc_fast,
    rust_nnue_eval_batch,
)


def load_mid_shards_from_dir(shards_dir: Path, pattern: str, weight_single: float, weight_ens: float, gid_add: int):
    xs, yws, yvs, vss, auxs, gids, sws = [], [], [], [], [], [], []
    for p in sorted(shards_dir.glob(pattern)):
        d = np.load(p)
        w = weight_ens if "ens" in p.name else weight_single
        xs.append(d["X"])
        yws.append(d["yw"])
        yvs.append(d["yv"])
        vss.append(d["vs"])
        auxs.append(d["aux"])
        gids.append(d["g"].astype(np.uint32) + np.uint32(gid_add))
        sws.append(np.full(len(d["yw"]), w, dtype=np.float32))
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(yws, axis=0),
        np.concatenate(yvs, axis=0),
        np.concatenate(vss, axis=0),
        np.concatenate(auxs, axis=0),
        np.concatenate(gids, axis=0),
        np.concatenate(sws, axis=0),
    )


def load_open_shards_from_dir(shards_dir: Path, pattern: str, weight_single: float, weight_ens: float, gid_add: int):
    x0s, x1s, yws, yvs, gids, sws = [], [], [], [], [], []
    for p in sorted(shards_dir.glob(pattern)):
        d = np.load(p)
        w = weight_ens if "ens" in p.name else weight_single
        x0s.append(d["X0"])
        x1s.append(d["X1"])
        yws.append(d["yw"])
        yvs.append(d["yv"])
        gids.append(d["g"].astype(np.uint32) + np.uint32(gid_add))
        sws.append(np.full(len(d["yw"]), w, dtype=np.float32))
    return (
        np.concatenate(x0s, axis=0),
        np.concatenate(x1s, axis=0),
        np.concatenate(yws, axis=0),
        np.concatenate(yvs, axis=0),
        np.concatenate(gids, axis=0),
        np.concatenate(sws, axis=0),
    )


def train_mid_wide_gpu(
    X: np.ndarray,
    yw: np.ndarray,
    yv: np.ndarray,
    vs: np.ndarray,
    aux: np.ndarray,
    gids: np.ndarray,
    sw: np.ndarray,
    device: torch.device,
    *,
    h1: int = 512,
    h2: int = 192,
    use_aux: bool = True,
    search_blend: float = 0.20,
    dropout: float = 0.14,
    wd: float = 6e-4,
    lr: float = 1.5e-3,
    epochs: int = 24,
    batch_size: int = 8192,
    n_folds: int = 7,
    val_mod: int = 0,
    seed: int = 7601,
    soft_logits: np.ndarray | None = None,
    distill_alpha: float = 0.0,
    tag: str = "Gen7-Mid",
) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    val_mask = (gids % n_folds) == val_mod
    tr_mask = ~val_mask

    mean = X[tr_mask].mean(axis=0).astype(np.float32)
    raw_std = X[tr_mask].std(axis=0).astype(np.float32)
    inv_std = np.where(raw_std < 1e-3, 0.0, 1.0 / np.maximum(raw_std, 1e-3)).astype(np.float32)

    X_tr = torch.from_numpy(((X[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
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
    yw_va_np = yw[val_mask].astype(np.float32)
    sw_va_np = sw[val_mask].astype(np.float32)
    yw_va = torch.from_numpy(yw_va_np).to(device)

    model = ResNnueMLP(IN_DIM_V3, h1, h2, dropout=dropout, activation=0, use_aux=use_aux).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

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
            wb = sw_tr[idx]
            logit, vp_p, aux_p = model(xb)
            l_bce = F.binary_cross_entropy_with_logits(logit, target_tr[idx], reduction="none")
            l_vp = F.huber_loss(vp_p, yv_tr[idx], delta=0.25, reduction="none")
            loss_vec = l_bce + 0.45 * l_vp
            if aux_p is not None and aux_tr is not None:
                ab = aux_tr[idx]
                l_lr = F.binary_cross_entropy_with_logits(aux_p[:, 0], ab[:, 0], reduction="none")
                l_la = F.binary_cross_entropy_with_logits(aux_p[:, 1], ab[:, 1], reduction="none")
                l_tl = F.huber_loss(aux_p[:, 2], ab[:, 2], delta=0.2, reduction="none")
                l_fv = F.huber_loss(aux_p[:, 3], ab[:, 3], delta=0.2, reduction="none")
                loss_vec = loss_vec + 0.05 * (l_lr + l_la) + 0.12 * (l_tl + l_fv)
            loss = (wb * loss_vec).sum() / wb.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_l = torch.cat([model(X_va[s : s + 32768])[0] for s in range(0, X_va.shape[0], 32768)])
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
                f"  [{tag} {h1}x{h2} s{seed} f{val_mod}] ep {ep:2d}/{epochs}: "
                f"bce={va_bce:.4f} (auc={va_auc:.4f}) | hi_bce={hi_bce:.4f} (auc={hi_auc:.4f}) ({time.time()-t0:.1f}s)",
                flush=True,
            )

    model.load_state_dict(best_state)
    cfg = export_folded_nnue(model, mean, raw_std)
    rn = load_rn_single(cfg)
    raw_va_sample = X[val_mask][:256]
    with torch.no_grad():
        py_l = model(X_va[:256])[0].cpu().numpy()
    rs_l = np.array([rn.eval_features(row.tolist()) for row in raw_va_sample], dtype=np.float32)
    parity_err = float(np.max(np.abs(py_l - rs_l)))
    assert parity_err < 1e-4, f"Parity mismatch: {parity_err}"
    print(f"  [{tag} s{seed} parity] max |py-rust|={parity_err:.2e} | best bce={best_bce:.4f} auc={best_auc:.4f} hi_auc={best_hi_auc:.4f}", flush=True)
    return cfg, {
        "h1": h1, "h2": h2, "use_aux": use_aux, "search_blend": search_blend,
        "seed": seed, "val_mod": val_mod, "val_bce_all": best_bce, "val_auc_all": best_auc,
        "val_bce_hi": best_hi_bce, "val_auc_hi": best_hi_auc, "parity_err": parity_err,
    }


def train_open_wide_gpu(
    X0: np.ndarray,
    X1: np.ndarray,
    yw: np.ndarray,
    yv: np.ndarray,
    gids: np.ndarray,
    sw: np.ndarray,
    device: torch.device,
    *,
    h1: int = 384,
    h2: int = 128,
    dropout: float = 0.14,
    wd: float = 6e-4,
    lr: float = 1.6e-3,
    epochs: int = 30,
    batch_size: int = 4096,
    n_folds: int = 7,
    val_mod: int = 0,
    seed: int = 8601,
    soft_logits: np.ndarray | None = None,
    distill_alpha: float = 0.0,
    tag: str = "Gen7-Open",
) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    val_mask = (gids % n_folds) == val_mod
    tr_mask = ~val_mask

    X_tr_both = np.concatenate([X0[tr_mask], X1[tr_mask]], axis=0)
    mean = X_tr_both.mean(axis=0).astype(np.float32)
    raw_std = X_tr_both.std(axis=0).astype(np.float32)
    inv_std = np.where(raw_std < 1e-3, 0.0, 1.0 / np.maximum(raw_std, 1e-3)).astype(np.float32)

    X0_tr = torch.from_numpy(((X0[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
    X1_tr = torch.from_numpy(((X1[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_tr = torch.from_numpy(yw[tr_mask].astype(np.float32)).to(device)
    yv_tr = torch.from_numpy(yv[tr_mask].astype(np.float32)).to(device)
    sw_tr = torch.from_numpy(sw[tr_mask].astype(np.float32)).to(device)

    if soft_logits is not None and distill_alpha > 0.0:
        soft_tr = torch.sigmoid(torch.from_numpy(soft_logits[tr_mask].astype(np.float32)).to(device))
        target_tr = (1.0 - distill_alpha) * yw_tr + distill_alpha * soft_tr
    else:
        target_tr = yw_tr

    X0_va = torch.from_numpy(((X0[val_mask] - mean) * inv_std).astype(np.float32)).to(device)
    X1_va = torch.from_numpy(((X1[val_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_va_np = yw[val_mask].astype(np.float32)
    yw_va = torch.from_numpy(yw_va_np).to(device)

    model = ResNnueMLP(IN_DIM_V3, h1, h2, dropout=dropout, activation=0, use_aux=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n_tr = X0_tr.shape[0]
    best_bce = 1e9
    best_auc = 0.0
    best_state = None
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
            va_l = 0.5 * (model(X0_va)[0] - model(X1_va)[0])
            va_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
            va_auc = roc_auc_fast(yw_va_np, va_l.cpu().numpy())

        if va_bce < best_bce:
            best_bce = va_bce
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs // 2, epochs):
            print(
                f"  [{tag} {h1}x{h2} s{seed} f{val_mod}] ep {ep:2d}/{epochs}: "
                f"bce={va_bce:.4f} (auc={va_auc:.4f}) ({time.time()-t0:.1f}s)",
                flush=True,
            )

    model.load_state_dict(best_state)
    cfg = export_folded_nnue(model, mean, raw_std)
    rn = load_rn_single(cfg)
    raw0, raw1 = X0[val_mask][:128], X1[val_mask][:128]
    with torch.no_grad():
        py_l = (0.5 * (model(X0_va[:128])[0] - model(X1_va[:128])[0])).cpu().numpy()
    rs_l = np.array(
        [0.5 * (rn.eval_features(r0.tolist()) - rn.eval_features(r1.tolist())) for r0, r1 in zip(raw0, raw1)],
        dtype=np.float32,
    )
    parity_err = float(np.max(np.abs(py_l - rs_l)))
    assert parity_err < 1e-4, f"Opening parity mismatch: {parity_err}"
    print(f"  [{tag} s{seed} parity] max |py-rust|={parity_err:.2e} | best bce={best_bce:.4f} auc={best_auc:.4f}", flush=True)
    return cfg, {"h1": h1, "h2": h2, "seed": seed, "val_mod": val_mod, "val_bce": best_bce, "val_auc": best_auc, "parity_err": parity_err}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/workspace/runs/76-rust-nnue-v3-gen7")
    ap.add_argument("--gen6-dir", type=str, default="/workspace/runs/75-rust-nnue-v3-gen6")
    ap.add_argument("--gen5-dir", type=str, default="/workspace/runs/74-rust-nnue-gen5")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    gen6_dir = Path(args.gen6_dir)
    gen5_dir = Path(args.gen5_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"=== Run 76 (Gen-7 4M-Row Wide Ens7) | device={device} ({gpu_name}) "
        f"| RAYON={os.environ.get('RAYON_NUM_THREADS', 'auto')} | out={out_dir} ===",
        flush=True,
    )

    spsa_payload = json.loads((PLAYERS_DIR / "spsa_leaf_params_v1.json").read_text(encoding="utf-8"))
    mid_p = [float(x) for x in spsa_payload["mid_params"]]
    open_p = [float(x) for x in spsa_payload["open_params"]]
    default_p = list(catan_rs.default_leaf_params())

    g6_s_mid = load_rn_list_from_json(gen6_dir / "gen6_mid_distill_single.json")
    g6_s_open = load_rn_list_from_json(gen6_dir / "gen6_open_distill_single.json")
    g6_e_mid = load_rn_list_from_json(gen6_dir / "gen6_mid_ens5.json")
    g6_e_open = load_rn_list_from_json(gen6_dir / "gen6_open_ens5.json")
    g5_e_mid = load_rn_list_from_json(gen5_dir / "gen5_mid_ens5.json")
    g5_e_open = load_rn_list_from_json(gen5_dir / "gen5_open_ens5.json")
    rnv2_mid = load_rn_list_from_json(PLAYERS_DIR / "nnue_mid_v2_ens5.json")
    rnv2_open = load_rn_list_from_json(PLAYERS_DIR / "nnue_open_v2_ens5.json")
    rnv1_mid = load_rn_list_from_json(PLAYERS_DIR / "nnue_mid_v1.json")
    rnv1_open = load_rn_list_from_json(PLAYERS_DIR / "nnue_open_v1.json")

    # =========================================================================
    # PHASE 1: Collect 180k Gen-7 Midgame + 120k Gen-7 Opening (Pure 176-feat!)
    # =========================================================================
    print("\n=== PHASE 1: Gen-7 Pure On-Policy 176-Feature Collection ===", flush=True)
    X7s, yw7s, yv7s, vs7s, aux7s, g7s = collect_mid_sharded(
        shards_dir, "g7_g6single_mid", 150000, 15000,
        base_seed=77_000_001, gid_offset=1_000_000,
        mid_p=mid_p, open_p=open_p, mid_nnue=g6_s_mid, open_nnue=g6_s_open,
        spsa_w=0.6, nnue_w=20.0, open_spsa_w=0.0, open_nnue_w=20.0,
        open_eps=0.16, mid_eps=0.11, samples_per_game=12,
    )
    X7e, yw7e, yv7e, vs7e, aux7e, g7e = collect_mid_sharded(
        shards_dir, "g7_g6ens5_mid", 30000, 5000,
        base_seed=77_500_001, gid_offset=1_300_000,
        mid_p=mid_p, open_p=open_p, mid_nnue=g6_e_mid, open_nnue=g6_e_open,
        spsa_w=0.6, nnue_w=20.0, open_spsa_w=0.0, open_nnue_w=20.0,
        open_eps=0.16, mid_eps=0.11, samples_per_game=12,
    )
    X0_7s, X1_7s, oyw7s, oyv7s, og7s = collect_open_sharded(
        shards_dir, "g7_g6single_open", 100000, 20000,
        base_seed=78_000_001, gid_offset=1_000_000,
        mid_p=mid_p, open_p=open_p, mid_nnue=g6_s_mid, open_nnue=g6_s_open,
        spsa_w=0.6, nnue_w=20.0, open_spsa_w=0.0, open_nnue_w=20.0,
        top_k_open=10, onpolicy_prob=0.50,
    )
    X0_7e, X1_7e, oyw7e, oyv7e, og7e = collect_open_sharded(
        shards_dir, "g7_g6ens5_open", 20000, 5000,
        base_seed=78_500_001, gid_offset=1_300_000,
        mid_p=mid_p, open_p=open_p, mid_nnue=g6_e_mid, open_nnue=g6_e_open,
        spsa_w=0.6, nnue_w=20.0, open_spsa_w=0.0, open_nnue_w=20.0,
        top_k_open=10, onpolicy_prob=0.50,
    )

    # Pool Gen-6 + Gen-7 with exponential generational weighting
    print("\n--- Pooling Gen-6 + Gen-7 Datasets ---", flush=True)
    X6, yw6, yv6, vs6, aux6, g6, sw6 = load_mid_shards_from_dir(gen6_dir / "shards", "g6_*_mid_*.npz", 1.0, 2.0, 0)
    X_mid = np.concatenate([X6, X7s, X7e], axis=0)
    yw_mid = np.concatenate([yw6, yw7s, yw7e], axis=0)
    yv_mid = np.concatenate([yv6, yv7s, yv7e], axis=0)
    vs_mid = np.concatenate([vs6, vs7s, vs7e], axis=0)
    aux_mid = np.concatenate([aux6, aux7s, aux7e], axis=0)
    g_mid = np.concatenate([g6, g7s, g7e], axis=0)
    sw_mid = np.concatenate([
        sw6,
        np.full(len(yw7s), 2.2, dtype=np.float32),
        np.full(len(yw7e), 4.0, dtype=np.float32),
    ])

    X0_6, X1_6, oyw6, oyv6, og6, osw6 = load_open_shards_from_dir(gen6_dir / "shards", "g6_*_open_*.npz", 1.0, 2.0, 0)
    X0_open = np.concatenate([X0_6, X0_7s, X0_7e], axis=0)
    X1_open = np.concatenate([X1_6, X1_7s, X1_7e], axis=0)
    yw_open = np.concatenate([oyw6, oyw7s, oyw7e], axis=0)
    yv_open = np.concatenate([oyv6, oyv7s, oyv7e], axis=0)
    g_open = np.concatenate([og6, og7s, og7e], axis=0)
    sw_open = np.concatenate([
        osw6,
        np.full(len(oyw7s), 2.2, dtype=np.float32),
        np.full(len(oyw7e), 4.0, dtype=np.float32),
    ])
    print(f"POOLED Gen6+Gen7: Mid={len(yw_mid):,} rows ({X_mid.shape[1]}f), Open={len(yw_open):,} games", flush=True)

    # =========================================================================
    # PHASE 2: 4-Way Wide Architecture Ablation on Full 3.96M Rows
    # =========================================================================
    print("\n=== PHASE 2: 4-Way Wide Capacity Ablation on 3.96M Rows ===", flush=True)
    abl_specs = [
        ("W1_512x192_Aux_SB20", dict(h1=512, h2=192, use_aux=True, search_blend=0.20, dropout=0.14)),
        ("W2_512x192_NoAux_SB20", dict(h1=512, h2=192, use_aux=False, search_blend=0.20, dropout=0.14)),
        ("W3_512x256_NoAux_SB20", dict(h1=512, h2=256, use_aux=False, search_blend=0.20, dropout=0.15)),
        ("W4_512x256_Aux_SB20", dict(h1=512, h2=256, use_aux=True, search_blend=0.20, dropout=0.15)),
    ]
    abl_res = []
    for name, sp in abl_specs:
        cfg_a, met_a = train_mid_wide_gpu(
            X_mid, yw_mid, yv_mid, vs_mid, aux_mid, g_mid, sw_mid, device,
            seed=7600, val_mod=0, epochs=22, tag=name, **sp,
        )
        mr = eval_match(
            f"[Abl76] {name} vs Gen6-Ens5",
            mid_p, open_p, [load_rn_single(cfg_a)], g6_e_open, (0.6, 20.0, 0.0, 20.0),
            g6_e_mid, g6_e_open, (0.6, 20.0, 0.0, 20.0),
            num_pairs=1000, seed=76_100_001,
        )
        abl_res.append({"name": name, "spec": sp, "metrics": met_a, "match": mr})
    best_abl = max(abl_res, key=lambda r: (r["match"]["win_rate"], -r["metrics"]["val_bce_all"]))
    bsp = best_abl["spec"]
    print(f"--> WINNER 4M-Row Wide Recipe: {best_abl['name']} (WR={100*best_abl['match']['win_rate']:.2f}%, bce={best_abl['metrics']['val_bce_all']:.4f})", flush=True)

    # =========================================================================
    # PHASE 3: Train 7-Model Diverse Wide Ensemble (Gen7-Ens7 & Gen7-Ens5)
    # =========================================================================
    print("\n=== PHASE 3: Training 7-Model Diverse Wide Gen-7 Ensemble ===", flush=True)
    bh1, bh2 = bsp["h1"], bsp["h2"]
    mid_shapes_7 = [
        (bh1, bh2, 771, 0),
        (bh1, 192 if bh2 == 256 else 256, 772, 1),
        (448, bh2, 773, 2),
        (512, 224, 774, 3),
        (384, bh2, 775, 4),
        (bh1, bh2, 776, 5),
        (448, 192, 777, 6),
    ]
    g7_mid_cfgs, g7_mid_mets = [], []
    for h1, h2, sd, fm in mid_shapes_7:
        cfg_m, met = train_mid_wide_gpu(
            X_mid, yw_mid, yv_mid, vs_mid, aux_mid, g_mid, sw_mid, device,
            h1=h1, h2=h2, use_aux=bsp["use_aux"], search_blend=bsp["search_blend"],
            dropout=bsp["dropout"], epochs=24, n_folds=7, val_mod=fm, seed=sd, tag="Gen7-Mid",
        )
        g7_mid_cfgs.append(cfg_m)
        g7_mid_mets.append(met)

    open_shapes_7 = [
        (384, 128, 871, 0),
        (320, 128, 872, 1),
        (384, 96, 873, 2),
        (448, 128, 874, 3),
        (256, 128, 875, 4),
        (384, 128, 876, 5),
        (320, 96, 877, 6),
    ]
    g7_open_cfgs, g7_open_mets = [], []
    for h1, h2, sd, fm in open_shapes_7:
        cfg_o, met = train_open_wide_gpu(
            X0_open, X1_open, yw_open, yv_open, g_open, sw_open, device,
            h1=h1, h2=h2, epochs=30, n_folds=7, val_mod=fm, seed=sd, tag="Gen7-Open",
        )
        g7_open_cfgs.append(cfg_o)
        g7_open_mets.append(met)

    (out_dir / "gen7_mid_ens7.json").write_text(json.dumps({"models": g7_mid_cfgs}), encoding="utf-8")
    (out_dir / "gen7_open_ens7.json").write_text(json.dumps({"models": g7_open_cfgs}), encoding="utf-8")
    (out_dir / "gen7_mid_ens5.json").write_text(json.dumps({"models": g7_mid_cfgs[:5]}), encoding="utf-8")
    (out_dir / "gen7_open_ens5.json").write_text(json.dumps({"models": g7_open_cfgs[:5]}), encoding="utf-8")

    g7_m7 = [load_rn_single(c) for c in g7_mid_cfgs]
    g7_o7 = [load_rn_single(c) for c in g7_open_cfgs]
    g7_m5 = g7_m7[:5]
    g7_o5 = g7_o7[:5]

    print("\n--- Gen-7 Weight & Size Sweep vs Gen6-Ens5 ---", flush=True)
    sweep_res = []
    for label, cm, co, w, ex in [
        ("Gen7-Ens5 mid(0.6,20)+open(0.0,20)", g7_m5, g7_o5, (0.6, 20.0, 0.0, 20.0), {}),
        ("Gen7-Ens7 mid(0.6,20)+open(0.0,20)", g7_m7, g7_o7, (0.6, 20.0, 0.0, 20.0), {}),
        ("Gen7-Ens7 mid(0.6,24)+open(0.0,22)", g7_m7, g7_o7, (0.6, 24.0, 0.0, 22.0), {}),
        ("Gen7-Ens7 mid(0.8,22)+open(0.0,20)", g7_m7, g7_o7, (0.8, 22.0, 0.0, 20.0), {}),
        ("Gen7-Ens7 mid(0.5,22)+open(0.0,20)", g7_m7, g7_o7, (0.5, 22.0, 0.0, 20.0), {}),
        ("Gen7-Ens7 mid(0.6,20)+Beam16x5", g7_m7, g7_o7, (0.6, 20.0, 0.0, 20.0), dict(cand_beam_width=16, cand_max_depth=5)),
    ]:
        r = eval_match(
            label, mid_p, open_p, cm, co, w,
            g6_e_mid, g6_e_open, (0.6, 20.0, 0.0, 20.0),
            num_pairs=1000, seed=76_200_001, extra_kw=ex,
        )
        sweep_res.append({"w": list(w), "extra": ex, **r})

    # Pick best standard-beam weight for fair apples-to-apples holdouts
    best_std = max([r for r in sweep_res if not r["extra"]], key=lambda r: (r["win_rate"], r["vp_diff"]))
    g7_w = tuple(best_std["w"])
    use_ens7 = "Ens7" in best_std["label"]
    best_m = g7_m7 if use_ens7 else g7_m5
    best_o = g7_o7 if use_ens7 else g7_o5
    best_tag = "Gen7-Ens7" if use_ens7 else "Gen7-Ens5"

    print(f"\n--- {best_tag} Untouched 4,000-Game Rust Holdouts (w={g7_w}) ---", flush=True)
    ho_g6 = eval_match(f"[Holdout] {best_tag} vs Gen6-Ens5", mid_p, open_p, best_m, best_o, g7_w, g6_e_mid, g6_e_open, (0.6, 20.0, 0.0, 20.0), 2000, 76_300_001)
    ho_g6_b16 = eval_match(f"[Holdout] {best_tag}(B16x5) vs Gen6-Ens5", mid_p, open_p, best_m, best_o, g7_w, g6_e_mid, g6_e_open, (0.6, 20.0, 0.0, 20.0), 2000, 76_310_001, extra_kw=dict(cand_beam_width=16, cand_max_depth=5))
    ho_g5 = eval_match(f"[Holdout] {best_tag} vs Gen5-Ens5", mid_p, open_p, best_m, best_o, g7_w, g5_e_mid, g5_e_open, (0.6, 20.0, 0.0, 20.0), 2000, 76_320_001)
    ho_v2 = eval_match(f"[Holdout] {best_tag} vs RN-v2", mid_p, open_p, best_m, best_o, g7_w, rnv2_mid, rnv2_open, (RN_V2_MID_W[0], RN_V2_MID_W[1], RN_V2_OPEN_W[0], RN_V2_OPEN_W[1]), 2000, 76_330_001)
    ho_pv2 = eval_match(f"[Holdout] {best_tag} vs Rust P V2", mid_p, open_p, best_m, best_o, g7_w, None, None, (1.0, 0.0, 1.0, 0.0), 2000, 76_340_001, opp_params=default_p, opp_open_params=default_p)

    # =========================================================================
    # PHASE 4: Super-Distill Gen7-Ens7 -> Fast Single 512x192 Net!
    # =========================================================================
    print("\n=== PHASE 4: Super-Distilling Gen7-Ens7 -> Fast Single 512x192 Net ===", flush=True)
    soft_mid = rust_nnue_eval_batch(g7_mid_cfgs, X_mid, device)
    dist_mid_cfg, dist_mid_met = train_mid_wide_gpu(
        X_mid, yw_mid, yv_mid, vs_mid, aux_mid, g_mid, sw_mid, device,
        h1=512, h2=192, use_aux=bsp["use_aux"], search_blend=0.0,
        dropout=0.06, wd=3e-4, lr=1.6e-3, epochs=28, n_folds=7, val_mod=0, seed=779,
        soft_logits=soft_mid, distill_alpha=0.70, tag="Gen7-Distill-Mid",
    )
    soft_o0 = rust_nnue_eval_batch(g7_open_cfgs, X0_open, device)
    soft_o1 = rust_nnue_eval_batch(g7_open_cfgs, X1_open, device)
    dist_open_cfg, dist_open_met = train_open_wide_gpu(
        X0_open, X1_open, yw_open, yv_open, g_open, sw_open, device,
        h1=384, h2=128, dropout=0.06, wd=3e-4, lr=1.6e-3, epochs=34, n_folds=7, val_mod=0, seed=879,
        soft_logits=0.5 * (soft_o0 - soft_o1), distill_alpha=0.70, tag="Gen7-Distill-Open",
    )
    (out_dir / "gen7_mid_distill_single.json").write_text(json.dumps(dist_mid_cfg), encoding="utf-8")
    (out_dir / "gen7_open_distill_single.json").write_text(json.dumps(dist_open_cfg), encoding="utf-8")

    ho_dist_g6 = eval_match(
        "[Holdout] Gen7-Distill-Single vs Gen6-Ens5",
        mid_p, open_p, [load_rn_single(dist_mid_cfg)], [load_rn_single(dist_open_cfg)], g7_w,
        g6_e_mid, g6_e_open, (0.6, 20.0, 0.0, 20.0), 2000, 76_350_001,
    )
    ho_dist_g7 = eval_match(
        f"[Holdout] Gen7-Distill-Single vs {best_tag}",
        mid_p, open_p, [load_rn_single(dist_mid_cfg)], [load_rn_single(dist_open_cfg)], g7_w,
        best_m, best_o, g7_w, 2000, 76_360_001,
    )

    summary = {
        "mid_rows_pooled": int(len(yw_mid)),
        "open_games_pooled": int(len(yw_open)),
        "ablations": abl_res,
        "best_abl": best_abl["name"],
        "mid_metrics": g7_mid_mets,
        "open_metrics": g7_open_mets,
        "sweep": sweep_res,
        "best_tag": best_tag,
        "best_weights": list(g7_w),
        "holdouts": {
            "vs_gen6": ho_g6,
            "vs_gen6_b16x5": ho_g6_b16,
            "vs_gen5": ho_g5,
            "vs_rn_v2": ho_v2,
            "vs_pv2": ho_pv2,
            "distill_vs_gen6": ho_dist_g6,
            "distill_vs_gen7": ho_dist_g7,
        },
        "distill_metrics": {"mid": dist_mid_met, "open": dist_open_met},
    }
    (out_dir / "run76_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL DONE! Summary saved to {out_dir / 'run76_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

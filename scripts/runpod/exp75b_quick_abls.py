"""Run 75b: Fast GPU Ablations on cached 1.80M-row Gen-6 176-feature shards (~10 min total).

Tests high-leverage NNUE training & export improvements before launching Gen-7+:
1. KataGo ScoreLead Fusion (w3_win + alpha_vp * w3_vp, ZERO extra inference FLOPs!)
2. ReLU + Aux Heads + Search-Blended Targets (SB15 / SB25)
3. Regularization + SWA (Stochastic Weight Averaging) + Wider ReLU (384x192 / 512x192)
4. Pure zero-SPSA check with ScoreLead Fusion
"""

from __future__ import annotations

import json
import math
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
    ResNnueMLP,
    elo_from_wr,
    eval_match,
    load_rn_list_from_json,
    load_rn_single,
    roc_auc_fast,
)


def export_folded_nnue_fused(
    model: ResNnueMLP, mean: np.ndarray, raw_std: np.ndarray, alpha_vp: float = 0.0
) -> dict[str, Any]:
    """Fold standardization AND optional KataGo ScoreLead (alpha_vp * fc3_vp) into w3/b3 (0 extra FLOPs!)."""
    model.eval()
    with torch.no_grad():
        w1 = model.fc1.weight.detach().cpu().numpy().astype(np.float64)
        b1 = model.fc1.bias.detach().cpu().numpy().astype(np.float64)
        w2 = model.fc2.weight.detach().cpu().numpy().astype(np.float64)
        b2 = model.fc2.bias.detach().cpu().numpy().astype(np.float64)
        w3 = model.fc3_win.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)
        b3 = float(model.fc3_win.bias.detach().cpu().numpy().reshape(-1)[0])
        if alpha_vp != 0.0:
            w3_vp = model.fc3_vp.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)
            b3_vp = float(model.fc3_vp.bias.detach().cpu().numpy().reshape(-1)[0])
            w3 = w3 + alpha_vp * w3_vp
            b3 = b3 + alpha_vp * b3_vp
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
        "alpha_vp": float(alpha_vp),
        "w1": w1_f.astype(np.float32).reshape(-1).tolist(),
        "b1": b1_f.astype(np.float32).tolist(),
        "w2": w2.astype(np.float32).reshape(-1).tolist(),
        "b2": b2.astype(np.float32).tolist(),
        "w3": w3.astype(np.float32).tolist(),
        "b3": float(np.float32(b3_f)),
        "w_skip": w_skip_f.astype(np.float32).tolist(),
    }


def load_gen6_mid_shards(shards_dir: Path):
    xs, yws, yvs, vss, auxs, gids, sws = [], [], [], [], [], [], []
    for p in sorted(shards_dir.glob("g6_*_mid_*.npz")):
        d = np.load(p)
        w = 2.5 if "ens5" in p.name else 1.0
        xs.append(d["X"])
        yws.append(d["yw"])
        yvs.append(d["yv"])
        vss.append(d["vs"])
        auxs.append(d["aux"])
        gids.append(d["g"])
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


def train_variant(
    X_full, yw, yv, vs, aux, gids, sw, device,
    *, h1=256, h2=128, dropout=0.08, wd=3e-4, lr=1.8e-3,
    use_aux=True, search_blend=0.0, vp_loss_w=0.55,
    epochs=24, batch_size=8192, swa_last=0, seed=7550, val_mod=0, tag="V",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    val_mask = (gids % 5) == val_mod
    tr_mask = ~val_mask

    mean = X_full[tr_mask].mean(axis=0).astype(np.float32)
    raw_std = X_full[tr_mask].std(axis=0).astype(np.float32)
    inv_std = np.where(raw_std < 1e-3, 0.0, 1.0 / np.maximum(raw_std, 1e-3)).astype(np.float32)

    X_tr = torch.from_numpy(((X_full[tr_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_tr = torch.from_numpy(yw[tr_mask].astype(np.float32)).to(device)
    yv_tr = torch.from_numpy(yv[tr_mask].astype(np.float32)).to(device)
    sw_tr = torch.from_numpy(sw[tr_mask].astype(np.float32)).to(device)
    aux_tr = torch.from_numpy(aux[tr_mask].astype(np.float32)).to(device) if use_aux else None

    if search_blend > 0.0:
        vs_prob = torch.sigmoid(torch.from_numpy(vs[tr_mask].astype(np.float32)).to(device))
        target_tr = (1.0 - search_blend) * yw_tr + search_blend * vs_prob
    else:
        target_tr = yw_tr

    X_va = torch.from_numpy(((X_full[val_mask] - mean) * inv_std).astype(np.float32)).to(device)
    yw_va_np = yw[val_mask].astype(np.float32)
    yw_va = torch.from_numpy(yw_va_np).to(device)

    model = ResNnueMLP(IN_DIM_V3, h1, h2, dropout=dropout, activation=0, use_aux=use_aux).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n_tr = X_tr.shape[0]
    best_bce = 1e9
    best_auc = 0.0
    best_state = None
    swa_accum: dict[str, torch.Tensor] | None = None
    swa_cnt = 0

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
            loss_vec = l_bce + vp_loss_w * l_vp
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
            va_l = torch.cat([model(X_va[s : s + 32768])[0] for s in range(0, X_va.shape[0], 32768)])
            va_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
            va_auc = roc_auc_fast(yw_va_np, va_l.cpu().numpy())

        if va_bce < best_bce:
            best_bce = va_bce
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if swa_last > 0 and ep > epochs - swa_last:
            if swa_accum is None:
                swa_accum = {k: v.detach().cpu().clone().float() for k, v in model.state_dict().items()}
            else:
                for k, v in model.state_dict().items():
                    swa_accum[k] += v.detach().cpu().float()
            swa_cnt += 1

    if swa_last > 0 and swa_accum is not None and swa_cnt > 0:
        swa_state = {k: v / swa_cnt for k, v in swa_accum.items()}
        model.load_state_dict(swa_state)
        model.eval()
        with torch.no_grad():
            va_l = torch.cat([model(X_va[s : s + 32768])[0] for s in range(0, X_va.shape[0], 32768)])
            swa_bce = float(F.binary_cross_entropy_with_logits(va_l, yw_va).item())
            swa_auc = roc_auc_fast(yw_va_np, va_l.cpu().numpy())
        print(f"  [{tag}] best_ep bce={best_bce:.4f} auc={best_auc:.4f} | SWA({swa_cnt}) bce={swa_bce:.4f} auc={swa_auc:.4f}", flush=True)
        if swa_bce > best_bce:
            model.load_state_dict(best_state)
    else:
        model.load_state_dict(best_state)
        print(f"  [{tag}] best_ep bce={best_bce:.4f} auc={best_auc:.4f}", flush=True)

    return model, mean, raw_std, best_bce, best_auc


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r75_dir = Path("/workspace/runs/75-rust-nnue-v3-gen6")
    r74_dir = Path("/workspace/runs/74-rust-nnue-gen5")
    spsa_payload = json.loads((PLAYERS_DIR / "spsa_leaf_params_v1.json").read_text(encoding="utf-8"))
    mid_p = [float(x) for x in spsa_payload["mid_params"]]
    open_p = [float(x) for x in spsa_payload["open_params"]]

    g6_ens_mid = load_rn_list_from_json(r75_dir / "gen6_mid_ens5.json")
    g6_ens_open = load_rn_list_from_json(r75_dir / "gen6_open_ens5.json")
    g5_ens_mid = load_rn_list_from_json(r74_dir / "gen5_mid_ens5.json")
    g5_ens_open = load_rn_list_from_json(r74_dir / "gen5_open_ens5.json")

    print("Loading 1.80M Gen-6 midgame shards...", flush=True)
    X, yw, yv, vs, aux, gids, sw = load_gen6_mid_shards(r75_dir / "shards")
    print(f"Loaded {len(yw):,} rows x {X.shape[1]} features.", flush=True)

    # 1. Test training recipes (single fold-0 model vs Gen6-Ens5 with fixed Gen6-Ens5 opening!)
    specs = [
        ("R0_Base_256x128_d06", dict(h1=256, h2=128, dropout=0.06, wd=1.5e-4, lr=2.2e-3, use_aux=False, search_blend=0.0, swa_last=0)),
        ("R1_Aux_256x128_d10_SWA", dict(h1=256, h2=128, dropout=0.10, wd=5e-4, lr=1.8e-3, use_aux=True, search_blend=0.0, swa_last=6)),
        ("R2_Aux_SB15_256x128_d10", dict(h1=256, h2=128, dropout=0.10, wd=5e-4, lr=1.8e-3, use_aux=True, search_blend=0.15, swa_last=6)),
        ("R3_Aux_SB25_256x128_d10", dict(h1=256, h2=128, dropout=0.10, wd=5e-4, lr=1.8e-3, use_aux=True, search_blend=0.25, swa_last=6)),
        ("R4_Aux_SB15_384x192_d12", dict(h1=384, h2=192, dropout=0.12, wd=6e-4, lr=1.5e-3, use_aux=True, search_blend=0.15, swa_last=6)),
        ("R5_Aux_SB15_512x192_d15", dict(h1=512, h2=192, dropout=0.15, wd=8e-4, lr=1.4e-3, use_aux=True, search_blend=0.15, swa_last=6)),
    ]
    trained = {}
    results = []
    for name, sp in specs:
        m, mu, std, bce, auc = train_variant(X, yw, yv, vs, aux, gids, sw, device, tag=name, **sp)
        trained[name] = (m, mu, std)
        cfg = export_folded_nnue_fused(m, mu, std, alpha_vp=0.0)
        res = eval_match(
            f"[75b] {name} vs Gen6-Ens5",
            mid_p, open_p, [load_rn_single(cfg)], g6_ens_open, (0.6, 20.0, 0.0, 20.0),
            g6_ens_mid, g6_ens_open, (0.6, 20.0, 0.0, 20.0),
            num_pairs=1000, seed=75_700_001,
        )
        results.append({"name": name, "bce": bce, "auc": auc, **res})

    best_r = max(results, key=lambda r: (r["win_rate"], -r["bce"]))
    best_name = best_r["name"]
    print(f"\n--> Best 75b Recipe: {best_name} (WR={100*best_r['win_rate']:.2f}%, bce={best_r['bce']:.4f})", flush=True)

    # 2. Test KataGo ScoreLead Fusion (alpha_vp) on the winning model!
    print("\n--- Testing KataGo ScoreLead Fusion (w3_win + alpha_vp * w3_vp) ---", flush=True)
    bm, bmu, bstd = trained[best_name]
    fusion_res = []
    for alpha_vp in [0.0, 0.4, 0.8, 1.4, 2.2]:
        cfg = export_folded_nnue_fused(bm, bmu, bstd, alpha_vp=alpha_vp)
        r_hyb = eval_match(
            f"[Fuse a={alpha_vp:.1f} hyb] vs Gen6-Ens5",
            mid_p, open_p, [load_rn_single(cfg)], g6_ens_open, (0.6, 20.0, 0.0, 20.0),
            g6_ens_mid, g6_ens_open, (0.6, 20.0, 0.0, 20.0),
            num_pairs=1000, seed=75_750_001,
        )
        fusion_res.append({"alpha_vp": alpha_vp, "mode": "hyb", **r_hyb})
        if alpha_vp in (0.0, 1.4, 2.2):
            r_pure = eval_match(
                f"[Fuse a={alpha_vp:.1f} PURE spsa=0] vs Gen6-Ens5",
                mid_p, open_p, [load_rn_single(cfg)], g6_ens_open, (0.0, 22.0, 0.0, 20.0),
                g6_ens_mid, g6_ens_open, (0.6, 20.0, 0.0, 20.0),
                num_pairs=500, seed=75_760_001,
            )
            fusion_res.append({"alpha_vp": alpha_vp, "mode": "pure", **r_pure})

    out_path = r75_dir / "exp75b_results.json"
    out_path.write_text(json.dumps({"recipes": results, "fusion": fusion_res}, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

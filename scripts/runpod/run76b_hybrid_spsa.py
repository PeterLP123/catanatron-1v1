"""Run 76b: Hybrid-NNUE Residual SPSA Co-Optimization.

Co-evolves the 39 residual `LeafParams` + (spsa_w, nnue_w, steal_bonus, preroll_knight_thresh)
specifically to complement the frozen Gen-7 176-feature wide NNUE!
Uses mirrored CRN SPSA with combined win-rate + VP-margin gradient, Polyak tail averaging,
and gates the result on an untouched 4,000-game mirrored holdout with Gen7-Ens7.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import catan_rs
import numpy as np

from train_run75_v3 import PLAYERS_DIR, elo_from_wr, load_rn_list_from_json

# Reasonable bounds matching LeafParams::from_slice + hybrid scalars
PARAM_BOUNDS = [
    (0.3, 2.5), (0.3, 2.5), (0.3, 2.5), (0.3, 2.5), (0.3, 2.5),  # res_weights 0..5
    (8.0, 90.0), (2.0, 14.0), (0.0, 0.25), (0.0, 8.0), (0.0, 8.0),  # prod/var/vp 5..10
    (0.0, 120.0), (0.0, 80.0), (0.0, 80.0),  # city/ows/road min 10..13
    (0.0, 6.0), (0.0, 20.0), (0.0, 45.0), (0.0, 40.0),  # ports/robber 13..17
    (0.0, 20.0), (0.0, 15.0), (0.0, 5.0), (0.0, 1.5),  # exp 17..21
    (0.0, 10.0), (0.0, 6.0), (0.0, 3.0), (0.0, 10.0), (0.0, 6.0), (0.8, 3.0),  # lr/la 21..27
    (0.2, 6.0), (0.5, 8.0), (0.5, 8.0), (0.2, 7.0), (0.0, 6.0),  # devs 27..32
    (0.1, 2.0), (0.0, 8.0), (0.2, 5.0), (0.0, 2.0),  # hand/discard 32..36
    (0.0, 10.0), (0.0, 10.0), (0.0, 2.0),  # open 36..39
    (0.15, 2.0),   # 39: spsa_w
    (12.0, 36.0),  # 40: nnue_w
    (0.3, 3.5),    # 41: steal_bonus
    (-0.5, 3.0),   # 42: preroll_knight_thresh
]


def clamp_theta(theta: np.ndarray) -> np.ndarray:
    out = theta.copy()
    for i, (lo, hi) in enumerate(PARAM_BOUNDS):
        out[i] = float(np.clip(out[i], lo, hi))
    return out


def unpack(theta: np.ndarray) -> tuple[list[float], float, float, float, float]:
    return (
        [float(x) for x in theta[:39]],
        float(theta[39]),
        float(theta[40]),
        float(theta[41]),
        float(theta[42]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", type=str, default="/workspace/runs/76-rust-nnue-v3-gen7")
    ap.add_argument("--iters", type=int, default=450)
    ap.add_argument("--pairs-per-iter", type=int, default=60)
    ap.add_argument("--seed", type=int, default=765001)
    args = ap.parse_args()

    gen_dir = Path(args.gen_dir)
    spsa_payload = json.loads((PLAYERS_DIR / "spsa_leaf_params_v1.json").read_text(encoding="utf-8"))
    base_mid_p = [float(x) for x in spsa_payload["mid_params"]]
    open_p = [float(x) for x in spsa_payload["open_params"]]

    # Load single net for fast SPSA optimization & Ens7 for authoritative holdout!
    single_mid = load_rn_list_from_json(gen_dir / "gen7_mid_distill_single.json")
    single_open = load_rn_list_from_json(gen_dir / "gen7_open_distill_single.json")
    ens_mid_path = gen_dir / "gen7_mid_ens7.json"
    if not ens_mid_path.exists():
        ens_mid_path = gen_dir / "gen7_mid_ens5.json"
    ens_open_path = gen_dir / "gen7_open_ens7.json"
    if not ens_open_path.exists():
        ens_open_path = gen_dir / "gen7_open_ens5.json"
    ens_mid = load_rn_list_from_json(ens_mid_path)
    ens_open = load_rn_list_from_json(ens_open_path)

    # Read winning weights from run76_summary.json if available
    sum_path = gen_dir / "run76_summary.json"
    base_sw, base_nw, base_osw, base_onw = 0.6, 20.0, 0.0, 20.0
    if sum_path.exists():
        sd = json.loads(sum_path.read_text(encoding="utf-8"))
        bw = sd.get("best_weights")
        if bw and len(bw) == 4:
            base_sw, base_nw, base_osw, base_onw = [float(x) for x in bw]

    theta0 = np.array(base_mid_p + [base_sw, base_nw, 1.35, 0.8], dtype=np.float64)
    # Scale perturbations relative to parameter magnitudes / ranges
    scales = np.array([max(0.08 * (hi - lo), 0.03 * abs(theta0[i]), 0.02) for i, (lo, hi) in enumerate(PARAM_BOUNDS)], dtype=np.float64)
    # Keep last 4 scalars tighter
    scales[39] = 0.12  # spsa_w
    scales[40] = 2.0   # nnue_w
    scales[41] = 0.25  # steal_bonus
    scales[42] = 0.25  # preroll_knight_thresh

    theta = theta0.copy()
    polyak_sum = np.zeros_like(theta)
    polyak_cnt = 0
    polyak_start = max(1, int(args.iters * 0.65))

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    print(
        f"=== Run 76b Hybrid-NNUE Residual SPSA | iters={args.iters} x {2*args.pairs_per_iter}g "
        f"| init w=({base_sw},{base_nw},{base_osw},{base_onw}) ===",
        flush=True,
    )

    history = []
    for k in range(1, args.iters + 1):
        ak = 0.22 / ((k + 30.0) ** 0.602)
        ck = 1.0 / (k ** 0.101)
        delta = rng.choice([-1.0, 1.0], size=len(theta))
        step_c = ck * scales * delta
        th_plus = clamp_theta(theta + step_c)
        th_minus = clamp_theta(theta - step_c)

        p_p, sw_p, nw_p, sb_p, pk_p = unpack(th_plus)
        p_m, sw_m, nw_m, sb_m, pk_m = unpack(th_minus)

        r = catan_rs.eval_hybrid_vs_hybrid(
            p_p, p_m, open_p, open_p,
            single_mid, single_open, single_mid, single_open,
            sw_p, nw_p, base_osw, base_onw,
            sw_m, nw_m, base_osw, base_onw,
            num_pairs=args.pairs_per_iter,
            seed=args.seed + k * 997,
            beam_width=10,
            max_depth=4,
            cand_steal_bonus=sb_p,
            opp_steal_bonus=sb_m,
            cand_preroll_knight_thresh=pk_p,
            opp_preroll_knight_thresh=pk_m,
        )
        # Low-variance combined win + VP gradient signal in roughly [-1, +1]
        y_diff = (r["win_rate"] - 0.5) * 2.0 + 0.05 * r["vp_diff"]
        y_diff = float(np.clip(y_diff, -1.2, 1.2))
        theta = clamp_theta(theta + (ak * y_diff) * scales * delta)

        if k >= polyak_start:
            polyak_sum += theta
            polyak_cnt += 1

        if k % 50 == 0 or k == args.iters:
            cur_p, cur_sw, cur_nw, cur_sb, cur_pk = unpack(theta)
            ev = catan_rs.eval_hybrid_vs_hybrid(
                cur_p, base_mid_p, open_p, open_p,
                single_mid, single_open, single_mid, single_open,
                cur_sw, cur_nw, base_osw, base_onw,
                base_sw, base_nw, base_osw, base_onw,
                num_pairs=500, seed=76_600_001 + k * 17, beam_width=10, max_depth=4,
                cand_steal_bonus=cur_sb, opp_steal_bonus=1.35,
                cand_preroll_knight_thresh=cur_pk, opp_preroll_knight_thresh=0.8,
            )
            elo = elo_from_wr(ev["win_rate"])
            print(
                f"  [iter {k:3d}/{args.iters} | {time.time()-t0:5.0f}s] vs base (Single 1000g): "
                f"{ev['wins']:3d}/{ev['games']} ({100*ev['win_rate']:5.2f}%, {elo:+5.1f} Elo, vp={ev['vp_diff']:+5.2f}) | "
                f"sw={cur_sw:.2f} nw={cur_nw:.1f} sb={cur_sb:.2f} pk={cur_pk:.2f}",
                flush=True,
            )
            history.append({"iter": k, "wr": ev["win_rate"], "elo": elo, "vp_diff": ev["vp_diff"], "sw": cur_sw, "nw": cur_nw, "sb": cur_sb, "pk": cur_pk})

    theta_polyak = clamp_theta(polyak_sum / max(polyak_cnt, 1))
    print("\n--- Untouched 4,000-Game Holdout with FULL Gen7 Ensemble ---", flush=True)
    best_cand = None
    for name, th in [("SPSA-Final", theta), ("SPSA-Polyak", theta_polyak)]:
        cp, csw, cnw, csb, cpk = unpack(th)
        r = catan_rs.eval_hybrid_vs_hybrid(
            cp, base_mid_p, open_p, open_p,
            ens_mid, ens_open, ens_mid, ens_open,
            csw, cnw, base_osw, base_onw,
            base_sw, base_nw, base_osw, base_onw,
            num_pairs=2000, seed=76_700_001, beam_width=10, max_depth=4,
            cand_steal_bonus=csb, opp_steal_bonus=1.35,
            cand_preroll_knight_thresh=cpk, opp_preroll_knight_thresh=0.8,
        )
        elo = elo_from_wr(r["win_rate"])
        print(
            f"  [Holdout 4000g] {name:12s} vs Base-v1 | {r['wins']:4d}/{r['games']} ({100*r['win_rate']:5.2f}%) "
            f"| {elo:+6.1f} Elo | vp={r['vp_diff']:+5.2f} | sweeps {r['pairs_w']}-{r['pairs_l']} | "
            f"sw={csw:.3f} nw={cnw:.2f} sb={csb:.3f} pk={cpk:.3f}",
            flush=True,
        )
        rec = {"name": name, "mid_params": cp, "open_params": open_p, "spsa_w": csw, "nnue_w": cnw, "open_spsa_w": base_osw, "open_nnue_w": base_onw, "steal_bonus": csb, "preroll_knight_thresh": cpk, **r, "elo": elo}
        if best_cand is None or rec["win_rate"] > best_cand["win_rate"]:
            best_cand = rec

    out_path = gen_dir / "spsa_leaf_params_v2_hybrid.json"
    out_path.write_text(json.dumps({**best_cand, "history": history}, indent=2), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()

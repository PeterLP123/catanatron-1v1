"""Exp 78b: Tactical A/Bs (EndTurn fix, Opening Roads P3, High nnue_w, Beam curve)
+ Properly-Scaled Adam-SPSA Residual Co-Optimization on Gen-9 224f NNUE.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import catan_rs
import numpy as np

from train_run77_v4_gen8 import PLAYERS_DIR, elo_from_wr, eval_m, load_rn_list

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
    (12.0, 44.0),  # 40: nnue_w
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
    ap.add_argument("--gen-dir", type=str, default="/workspace/runs/78-rust-nnue-v4-gen9")
    ap.add_argument("--prefix", type=str, default="gen9")
    ap.add_argument("--spsa-iters", type=int, default=260)
    ap.add_argument("--spsa-pairs", type=int, default=80)
    ap.add_argument("--skip-spsa", action="store_true")
    args = ap.parse_args()

    gdir = Path(args.gen_dir)
    pp = args.prefix
    spsa_p = json.loads((PLAYERS_DIR / "spsa_leaf_params_v1.json").read_text(encoding="utf-8"))
    base_mid_p = [float(x) for x in spsa_p["mid_params"]]
    open_p = [float(x) for x in spsa_p["open_params"]]

    fast_m = load_rn_list(gdir / f"{pp}_mid_distill_fast.json")
    fast_o = load_rn_list(gdir / f"{pp}_open_distill_fast.json")
    ba_m = load_rn_list(gdir / f"{pp}_mid_ba_ens5.json")
    ba_o = load_rn_list(gdir / f"{pp}_open_ba_ens5.json")

    base_w = (0.8, 26.0, 0.0, 22.0)
    results: dict = {}

    print("=== PART 1: Surgical Tactical & Search A/Bs (4,000 mirrored games each on Fast-Single) ===", flush=True)
    # 1. Tactical EndTurn fix (Knight + Monopoly post-gain)
    r_et = eval_m(
        "Tactical-EndTurnFix vs Base", base_mid_p, open_p, fast_m, fast_o, base_w,
        fast_m, fast_o, base_w, 2000, 785_100_001,
        extra_kw=dict(
            cand_eval_opening_roads=True, opp_eval_opening_roads=True,
            cand_tactical_endturn_fix=True, opp_tactical_endturn_fix=False,
        ),
    )
    results["tactical_endturn_fix_single"] = r_et

    # 2. Opening Roads P3 (placements #3 & #4 vs #4 only)
    r_p3 = eval_m(
        "Opening-Roads-P3+P4 vs P4-only", base_mid_p, open_p, fast_m, fast_o, base_w,
        fast_m, fast_o, base_w, 2000, 785_200_001,
        extra_kw=dict(
            cand_eval_opening_roads=True, opp_eval_opening_roads=True,
            cand_opening_roads_p3=True, opp_opening_roads_p3=False,
        ),
    )
    results["opening_roads_p3_single"] = r_p3

    # 3. High nnue_w fine sweep on Fast-Single (4,000 games each)
    w_res = []
    for cand_w in [(0.8, 30.0, 0.0, 24.0), (0.8, 34.0, 0.0, 24.0), (0.6, 28.0, 0.0, 22.0), (0.6, 34.0, 0.0, 24.0)]:
        rw = eval_m(
            f"Weights {cand_w} vs {base_w}", base_mid_p, open_p, fast_m, fast_o, cand_w,
            fast_m, fast_o, base_w, 2000, 785_300_001,
            extra_kw=dict(cand_eval_opening_roads=True, opp_eval_opening_roads=True),
        )
        w_res.append({"w": list(cand_w), **rw})
    results["weight_sweep_single"] = w_res

    # 4. Beam curve: 20x5 and 24x6 vs 16x5 (2,000 games each)
    b_res = []
    for bw, md in [(20, 5), (24, 6)]:
        rb = eval_m(
            f"Beam {bw}x{md} vs 16x5", base_mid_p, open_p, fast_m, fast_o, base_w,
            fast_m, fast_o, base_w, 1000, 785_400_001,
            extra_kw=dict(
                cand_eval_opening_roads=True, opp_eval_opening_roads=True,
                cand_beam_width=bw, cand_max_depth=md,
                opp_beam_width=16, opp_max_depth=5,
            ),
        )
        b_res.append({"bw": bw, "md": md, **rb})
    results["beam_curve_single"] = b_res

    # Confirm any positive tactical fix on FULL BA-Ens5 (4,000 games!)
    use_et = r_et["win_rate"] > 0.504
    use_p3 = r_p3["win_rate"] > 0.504
    if use_et or use_p3:
        print(f"\n--- Confirming Tactical Winners on FULL BA-Ens5 (et={use_et}, p3={use_p3}) ---", flush=True)
        r_ba_tac = eval_m(
            f"BA-Ens5(et={use_et},p3={use_p3}) vs BA-Ens5", base_mid_p, open_p, ba_m, ba_o, base_w,
            ba_m, ba_o, base_w, 2000, 785_500_001,
            extra_kw=dict(
                cand_eval_opening_roads=True, opp_eval_opening_roads=True,
                cand_tactical_endturn_fix=use_et, opp_tactical_endturn_fix=False,
                cand_opening_roads_p3=use_p3, opp_opening_roads_p3=False,
            ),
        )
        results["tactical_confirm_ba_ens5"] = r_ba_tac

    best_w_rec = max([{"w": list(base_w), "win_rate": 0.5, "vp_diff": 0.0}] + w_res, key=lambda x: (x["win_rate"], x["vp_diff"]))
    init_w = tuple(float(x) for x in best_w_rec["w"])
    print(f"\nSelected init weights for SPSA: {init_w}", flush=True)

    if not args.skip_spsa:
        print(f"\n=== PART 2: Adam-SPSA Residual Co-Optimization ({args.spsa_iters} iters x {2*args.spsa_pairs}g) ===", flush=True)
        theta0 = np.array(base_mid_p + [init_w[0], init_w[1], 1.35, 0.8], dtype=np.float64)
        scales = np.array(
            [max(0.08 * (hi - lo), 0.04 * abs(theta0[i]), 0.03) for i, (lo, hi) in enumerate(PARAM_BOUNDS)],
            dtype=np.float64,
        )
        scales[39] = 0.14  # spsa_w
        scales[40] = 2.5   # nnue_w
        scales[41] = 0.25  # steal_bonus
        scales[42] = 0.25  # preroll_knight_thresh

        theta = theta0.copy()
        m_adam = np.zeros_like(theta)
        v_adam = np.zeros_like(theta)
        beta1, beta2, eps = 0.65, 0.95, 1e-8
        polyak_sum = np.zeros_like(theta)
        polyak_cnt = 0
        polyak_start = int(args.spsa_iters * 0.60)
        rng = np.random.default_rng(785999)
        t0 = time.time()
        history = []

        for k in range(1, args.spsa_iters + 1):
            frac = (k - 1) / max(args.spsa_iters - 1, 1)
            lr_k = 0.015 + 0.5 * (0.075 - 0.015) * (1.0 + math.cos(math.pi * frac))
            ck = 0.85 / (k ** 0.101)
            delta = rng.choice([-1.0, 1.0], size=len(theta))
            step_c = ck * scales * delta
            th_p = clamp_theta(theta + step_c)
            th_m = clamp_theta(theta - step_c)
            p_p, sw_p, nw_p, sb_p, pk_p = unpack(th_p)
            p_m, sw_m, nw_m, sb_m, pk_m = unpack(th_m)

            r = catan_rs.eval_hybrid_vs_hybrid(
                p_p, p_m, open_p, open_p,
                fast_m, fast_o, fast_m, fast_o,
                sw_p, nw_p, init_w[2], init_w[3],
                sw_m, nw_m, init_w[2], init_w[3],
                num_pairs=args.spsa_pairs,
                seed=785_600_001 + k * 1009,
                beam_width=10, max_depth=4,
                cand_steal_bonus=sb_p, opp_steal_bonus=sb_m,
                cand_preroll_knight_thresh=pk_p, opp_preroll_knight_thresh=pk_m,
                cand_eval_opening_roads=True, opp_eval_opening_roads=True,
                cand_tactical_endturn_fix=use_et, opp_tactical_endturn_fix=use_et,
            )
            # Normalized gradient in scales-coordinates: g_i = y_diff / (2 * ck) * delta_i
            y_diff = (r["win_rate"] - 0.5) * 2.0 + 0.06 * r["vp_diff"]
            g = (float(np.clip(y_diff, -1.5, 1.5)) / (2.0 * ck)) * delta
            m_adam = beta1 * m_adam + (1.0 - beta1) * g
            v_adam = beta2 * v_adam + (1.0 - beta2) * (g * g)
            m_hat = m_adam / (1.0 - beta1 ** k)
            v_hat = v_adam / (1.0 - beta2 ** k)
            step = lr_k * (m_hat / (np.sqrt(v_hat) + eps)) * scales
            theta = clamp_theta(theta + step)

            if k >= polyak_start:
                polyak_sum += theta
                polyak_cnt += 1

            if k % 25 == 0 or k == args.spsa_iters:
                drift = float(np.sqrt(np.mean(((theta - theta0) / scales) ** 2)))
                cur_p, cur_sw, cur_nw, cur_sb, cur_pk = unpack(theta)
                ev = catan_rs.eval_hybrid_vs_hybrid(
                    cur_p, base_mid_p, open_p, open_p,
                    fast_m, fast_o, fast_m, fast_o,
                    cur_sw, cur_nw, init_w[2], init_w[3],
                    init_w[0], init_w[1], init_w[2], init_w[3],
                    num_pairs=500, seed=785_700_001 + k * 23,
                    beam_width=10, max_depth=4,
                    cand_steal_bonus=cur_sb, opp_steal_bonus=1.35,
                    cand_preroll_knight_thresh=cur_pk, opp_preroll_knight_thresh=0.8,
                    cand_eval_opening_roads=True, opp_eval_opening_roads=True,
                    cand_tactical_endturn_fix=use_et, opp_tactical_endturn_fix=use_et,
                )
                elo = elo_from_wr(ev["win_rate"])
                print(
                    f"  [iter {k:3d}/{args.spsa_iters} | {time.time()-t0:5.0f}s | drift={drift:.2f}s] "
                    f"vs base (1000g): {ev['wins']:3d}/{ev['games']} ({100*ev['win_rate']:5.2f}%, {elo:+5.1f} Elo, vp={ev['vp_diff']:+5.2f}) | "
                    f"sw={cur_sw:.2f} nw={cur_nw:.1f} sb={cur_sb:.2f} pk={cur_pk:.2f}",
                    flush=True,
                )
                history.append({"iter": k, "drift": drift, "wr": ev["win_rate"], "elo": elo, "vp_diff": ev["vp_diff"], "sw": cur_sw, "nw": cur_nw, "sb": cur_sb, "pk": cur_pk})

        theta_polyak = clamp_theta(polyak_sum / max(polyak_cnt, 1))
        print("\n--- Untouched 4,000-Game Holdout with FULL Gen9-BA-Ens5 ---", flush=True)
        best_cand = None
        for name, th in [("SPSA-Final", theta), ("SPSA-Polyak", theta_polyak)]:
            cp, csw, cnw, csb, cpk = unpack(th)
            r = catan_rs.eval_hybrid_vs_hybrid(
                cp, base_mid_p, open_p, open_p,
                ba_m, ba_o, ba_m, ba_o,
                csw, cnw, init_w[2], init_w[3],
                base_w[0], base_w[1], base_w[2], base_w[3],
                num_pairs=2000, seed=785_800_001,
                beam_width=16, max_depth=5,
                cand_steal_bonus=csb, opp_steal_bonus=1.35,
                cand_preroll_knight_thresh=cpk, opp_preroll_knight_thresh=0.8,
                cand_eval_opening_roads=True, opp_eval_opening_roads=True,
                cand_tactical_endturn_fix=use_et, opp_tactical_endturn_fix=use_et,
            )
            elo = elo_from_wr(r["win_rate"])
            print(
                f"  [Holdout 4000g] {name:12s} vs Base-v1 | {r['wins']:4d}/{r['games']} ({100*r['win_rate']:5.2f}%) "
                f"| {elo:+6.1f} Elo | vp={r['vp_diff']:+5.2f} | sweeps {r['pairs_w']}-{r['pairs_l']} | "
                f"sw={csw:.3f} nw={cnw:.2f} sb={csb:.3f} pk={cpk:.3f}",
                flush=True,
            )
            rec = {
                "name": name, "mid_params": cp, "open_params": open_p,
                "spsa_w": csw, "nnue_w": cnw, "open_spsa_w": init_w[2], "open_nnue_w": init_w[3],
                "steal_bonus": csb, "preroll_knight_thresh": cpk, **r, "elo": elo,
            }
            if best_cand is None or rec["win_rate"] > best_cand["win_rate"]:
                best_cand = rec

        out_spsa = gdir / "spsa_leaf_params_v2_hybrid.json"
        out_spsa.write_text(json.dumps({**best_cand, "history": history}, indent=2), encoding="utf-8")
        results["spsa_best"] = best_cand
        print(f"Saved {out_spsa}", flush=True)

    out_res = gdir / "exp78b_results.json"
    out_res.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nALL EXP78B DONE! Saved {out_res}", flush=True)


if __name__ == "__main__":
    main()

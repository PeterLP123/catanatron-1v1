#!/usr/bin/env python3
"""Online bounded evolutionary search over strictly monotonic causal planner weights.

Unlike offline win-probability regression (which suffers from causal confounding
such as penalizing unspent cards or open buildable sites), this optimizer
evaluates every candidate directly via paired mirrored gameplay (each board
seed played in both Seat 0 and Seat 1) against the incumbent ``ColonistPlannerPlayer``.

All weights remain strictly positive and bounded inside monotonic intervals,
preserving the hidden-information boundary by construction.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from catanatron.colonist_1v1 import create_colonist_1v1_game
from catanatron.colonist_1v1_eval import resolve_eval_seed
from catanatron.models.enums import RESOURCES
from catanatron.models.player import Color
from catanatron.players.colonist_planner import (
    LEAF_WEIGHT_PRESETS,
    ColonistPlannerPlayer,
)


# Compact 11-parameter strictly monotonic causal weight space.
PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "WOOD": (0.70, 1.35),
    "BRICK": (0.75, 1.35),
    "SHEEP": (0.70, 1.30),
    "WHEAT": (0.95, 1.50),
    "ORE": (0.95, 1.55),
    "prod_weight": (22.0, 48.0),
    "prod_decay_slope": (0.04, 0.13),
    "vp_endgame_slope": (0.6, 3.5),
    "army_mult": (0.65, 1.85),
    "knight_in_hand": (1.1, 3.2),
    "port_mult": (0.65, 1.85),
}
PARAM_ORDER = tuple(PARAM_BOUNDS.keys())


def weights_to_vector(weights: dict[str, Any]) -> np.ndarray:
    res = weights["resource_weights"]
    return np.array(
        [
            float(res["WOOD"]),
            float(res["BRICK"]),
            float(res["SHEEP"]),
            float(res["WHEAT"]),
            float(res["ORE"]),
            float(weights["prod_weight"]),
            float(weights["prod_decay_slope"]),
            float(weights["vp_endgame_slope"]),
            float(weights["army_mult"]),
            float(weights["knight_in_hand"]),
            float(weights["port_mult"]),
        ],
        dtype=np.float64,
    )


def vector_to_weights(vec: np.ndarray, template: dict[str, Any] | None = None) -> dict[str, Any]:
    base = copy.deepcopy(template or LEAF_WEIGHT_PRESETS["default"])
    clipped = []
    for i, name in enumerate(PARAM_ORDER):
        lo, hi = PARAM_BOUNDS[name]
        clipped.append(float(np.clip(vec[i], lo, hi)))
    # Normalize resource weights to keep mean ~1.034 (matching default scale).
    res_raw = np.array(clipped[:5], dtype=np.float64)
    res_scaled = res_raw * (5.17 / float(res_raw.sum()))
    res_dict = {}
    for i, r in enumerate(RESOURCES):
        lo, hi = PARAM_BOUNDS[r]
        res_dict[r] = round(float(np.clip(res_scaled[i], lo, hi)), 4)
    base["resource_weights"] = res_dict
    base["prod_weight"] = round(clipped[5], 3)
    base["prod_decay_slope"] = round(clipped[6], 4)
    base["vp_endgame_slope"] = round(clipped[7], 3)
    base["army_mult"] = round(clipped[8], 3)
    base["knight_in_hand"] = round(clipped[9], 3)
    base["port_mult"] = round(clipped[10], 3)
    return base


def _make_player(
    color: Color, weights: dict[str, Any], *, port_aware_opening: bool
) -> ColonistPlannerPlayer:
    player = ColonistPlannerPlayer(
        color,
        beam_width=10,
        max_depth=4,
        opening_search=True,
        use_card_counter=True,
        opponent_lookahead=False,
        port_aware_opening=port_aware_opening,
    )
    player._leaf_weights = weights
    return player


def evaluate_paired_mirrored(
    cand_weights: dict[str, Any],
    base_weights: dict[str, Any],
    *,
    num_pairs: int,
    base_seed: int,
    port_aware_opening: bool = False,
) -> dict[str, float]:
    """Play ``num_pairs`` mirrored Colonist 1v1 pairs (2*num_pairs total games)."""
    wins = 0
    seat0_wins = 0
    seat1_wins = 0
    vp_diff_sum = 0.0
    pair_score_sum = 0.0  # +1 win-both, 0 split, -1 lose-both

    for pair_idx in range(num_pairs):
        seed = base_seed + pair_idx * 97
        pair_wins = 0
        for seat in (0, 1):
            if seat == 0:
                p0 = _make_player(Color.RED, cand_weights, port_aware_opening=port_aware_opening)
                p1 = _make_player(Color.BLUE, base_weights, port_aware_opening=port_aware_opening)
                cand_color, opp_color = Color.RED, Color.BLUE
            else:
                p0 = _make_player(Color.RED, base_weights, port_aware_opening=port_aware_opening)
                p1 = _make_player(Color.BLUE, cand_weights, port_aware_opening=port_aware_opening)
                cand_color, opp_color = Color.BLUE, Color.RED

            game = create_colonist_1v1_game([p0, p1], seed=seed)
            winner = game.play()
            from catanatron.state_functions import get_actual_victory_points

            cand_vp = get_actual_victory_points(game.state, cand_color)
            opp_vp = get_actual_victory_points(game.state, opp_color)
            vp_diff_sum += cand_vp - opp_vp
            if winner == cand_color:
                wins += 1
                pair_wins += 1
                if seat == 0:
                    seat0_wins += 1
                else:
                    seat1_wins += 1
        pair_score_sum += pair_wins - 1

    games = 2 * num_pairs
    return {
        "games": games,
        "wins": wins,
        "win_rate": wins / games,
        "seat0_win_rate": seat0_wins / num_pairs,
        "seat1_win_rate": seat1_wins / num_pairs,
        "avg_vp_diff": vp_diff_sum / games,
        "net_pair_wins": pair_score_sum,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--pop-size", type=int, default=4)
    parser.add_argument("--pairs-per-eval", type=int, default=20)
    parser.add_argument("--confirm-pairs", type=int, default=60)
    parser.add_argument("--sigma", type=float, default=0.14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-dev-round", type=int, default=73)
    parser.add_argument("--port-aware-opening", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    base_weights = copy.deepcopy(LEAF_WEIGHT_PRESETS["default"])
    incumbent_weights = copy.deepcopy(base_weights)
    incumbent_vec = weights_to_vector(incumbent_weights)

    spans = np.array(
        [PARAM_BOUNDS[name][1] - PARAM_BOUNDS[name][0] for name in PARAM_ORDER],
        dtype=np.float64,
    )

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for gen in range(args.generations):
        gen_sigma = args.sigma * (0.85**gen)
        gen_seed = resolve_eval_seed(
            suite="dev", seed_round=args.start_dev_round + gen
        )
        print(
            f"\n=== Generation {gen + 1}/{args.generations} "
            f"(sigma={gen_sigma:.3f}, dev round {args.start_dev_round + gen}, "
            f"{2 * args.pairs_per_eval} paired games/candidate) ==="
        )
        best_gen_candidate = None
        best_gen_metrics = None

        for cand_idx in range(args.pop_size):
            # Antithetic perturbation pairs for cleaner exploration.
            if cand_idx % 2 == 0:
                noise = rng.normal(0.0, gen_sigma, size=len(PARAM_ORDER))
                delta = noise * spans
            else:
                delta = -delta  # type: ignore[misc]
            cand_vec = incumbent_vec + delta
            cand_weights = vector_to_weights(cand_vec, base_weights)

            t0 = time.perf_counter()
            metrics = evaluate_paired_mirrored(
                cand_weights,
                incumbent_weights,
                num_pairs=args.pairs_per_eval,
                base_seed=gen_seed,
                port_aware_opening=args.port_aware_opening,
            )
            elapsed = time.perf_counter() - t0
            print(
                f"  cand {cand_idx + 1}: {metrics['wins']}/{metrics['games']} "
                f"({metrics['win_rate'] * 100:.1f}%, vp={metrics['avg_vp_diff']:+.2f}, "
                f"s0={metrics['seat0_win_rate'] * 100:.0f}%/s1={metrics['seat1_win_rate'] * 100:.0f}%) "
                f"in {elapsed:.1f}s"
            )
            history.append(
                {
                    "gen": gen,
                    "cand_idx": cand_idx,
                    "weights": cand_weights,
                    "metrics_vs_incumbent": metrics,
                }
            )
            if best_gen_metrics is None or (
                metrics["win_rate"],
                metrics["avg_vp_diff"],
            ) > (best_gen_metrics["win_rate"], best_gen_metrics["avg_vp_diff"]):
                best_gen_metrics = metrics
                best_gen_candidate = cand_weights

        # Only accept a challenger if it clears >= 55% win rate AND positive VP diff.
        if (
            best_gen_candidate is not None
            and best_gen_metrics is not None
            and best_gen_metrics["win_rate"] >= 0.55
            and best_gen_metrics["avg_vp_diff"] > 0.0
        ):
            print(
                f"  -> PROMOTED new incumbent! ({best_gen_metrics['win_rate'] * 100:.1f}%, "
                f"vp={best_gen_metrics['avg_vp_diff']:+.2f})"
            )
            incumbent_weights = best_gen_candidate
            incumbent_vec = weights_to_vector(incumbent_weights)
            out_path = args.out_dir / "best_causal_weights.json"
            out_path.write_text(
                json.dumps(
                    {
                        "kind": "causal_weights",
                        "weights": incumbent_weights,
                        "generation": gen,
                        "metrics_vs_prev": best_gen_metrics,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            print("  -> No challenger cleared >=55% gate; keeping incumbent.")

    # Fresh held-out confirmation vs original default weights.
    confirm_round = args.start_dev_round + args.generations
    confirm_seed = resolve_eval_seed(suite="dev", seed_round=confirm_round)
    print(
        f"\n=== Held-out confirmation vs default (dev round {confirm_round}, "
        f"{2 * args.confirm_pairs} paired games) ==="
    )
    confirm_metrics = evaluate_paired_mirrored(
        incumbent_weights,
        base_weights,
        num_pairs=args.confirm_pairs,
        base_seed=confirm_seed,
        port_aware_opening=args.port_aware_opening,
    )
    print(
        f"Confirmed vs default: {confirm_metrics['wins']}/{confirm_metrics['games']} "
        f"({confirm_metrics['win_rate'] * 100:.1f}%, vp={confirm_metrics['avg_vp_diff']:+.2f}, "
        f"s0={confirm_metrics['seat0_win_rate'] * 100:.0f}%/s1={confirm_metrics['seat1_win_rate'] * 100:.0f}%)"
    )

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "port_aware_opening": args.port_aware_opening,
        "best_weights": incumbent_weights,
        "confirm_round": confirm_round,
        "confirm_vs_default": confirm_metrics,
        "history": history,
    }
    (args.out_dir / "best_causal_weights.json").write_text(
        json.dumps({"kind": "causal_weights", "weights": incumbent_weights}, indent=2),
        encoding="utf-8",
    )
    (args.out_dir / "tuning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved results to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

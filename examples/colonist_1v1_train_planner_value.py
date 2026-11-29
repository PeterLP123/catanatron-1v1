#!/usr/bin/env python3
"""Collect P-vs-P / P-vs-F self-play games and train calibrated Colonist 1v1 leaf value models.

Trains both a standardized 33-feature linear win-probability model and a small
pure-NumPy-exportable ReLU MLP (33 -> 64 -> 32 -> 1) on whole-game splits, then
compares their held-out AUC/Brier directly against P V2's heuristic leaf.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from catanatron.colonist_1v1 import create_colonist_1v1_game
from catanatron.models.enums import ActionType
from catanatron.models.player import Color
from catanatron.players.colonist_planner import (
    ColonistPlannerPlayer,
    colonist_1v1_leaf_value,
)
from catanatron.players.planner_value import (
    NUM_PLANNER_FEATURES,
    PLANNER_FEATURE_NAMES,
    extract_colonist_1v1_features,
)
from catanatron.players.value import ValueFunctionPlayer
from catanatron.state_functions import get_actual_victory_points


def _binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if not n_pos or not n_neg:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def collect_self_play_states(
    *,
    num_pp_games: int,
    num_pf_games: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Play balanced-seat P-vs-P and P-vs-F games and collect (features, heuristic, outcome, margin)."""
    features_list: list[np.ndarray] = []
    heuristic_list: list[float] = []
    game_ids: list[int] = []
    outcomes: list[float] = []
    margins: list[float] = []

    total_games = num_pp_games + num_pf_games
    started = time.perf_counter()

    for idx in range(total_games):
        is_pf = idx >= num_pp_games
        if not is_pf:
            p0 = ColonistPlannerPlayer(Color.BLUE)
            p1 = ColonistPlannerPlayer(Color.RED)
        elif idx % 2 == 0:
            p0 = ColonistPlannerPlayer(Color.BLUE)
            p1 = ValueFunctionPlayer(Color.RED)
        else:
            p0 = ValueFunctionPlayer(Color.BLUE)
            p1 = ColonistPlannerPlayer(Color.RED)

        game = create_colonist_1v1_game([p0, p1], seed=seed + idx)
        pending: list[tuple[Color, np.ndarray, float]] = []

        while game.winning_color() is None and game.state.num_turns < 1000:
            cur = game.state.current_color()
            actions = game.playable_actions
            # Record states at genuine strategic decision points (including setup & post-roll).
            if len(actions) > 1:
                is_end = any(a.action_type == ActionType.END_TURN for a in actions)
                feat = extract_colonist_1v1_features(
                    game, cur, is_end_of_turn=is_end
                )
                heur = colonist_1v1_leaf_value(game, cur, is_end_of_turn=is_end)
                pending.append((cur, feat, heur))
            game.play_tick()

        winner = game.winning_color()
        if winner is None:
            continue

        vp_blue = get_actual_victory_points(game.state, Color.BLUE)
        vp_red = get_actual_victory_points(game.state, Color.RED)
        for cur, feat, heur in pending:
            won = 1.0 if cur == winner else 0.0
            margin = float(vp_blue - vp_red) if cur == Color.BLUE else float(vp_red - vp_blue)
            features_list.append(feat)
            heuristic_list.append(heur)
            game_ids.append(idx)
            outcomes.append(won)
            margins.append(margin)

        if (idx + 1) % 50 == 0 or (idx + 1) == total_games:
            elapsed = time.perf_counter() - started
            print(
                f"  collected {idx + 1}/{total_games} games "
                f"({len(features_list):,} states, {elapsed:.1f}s)"
            )

    return {
        "features": np.asarray(features_list, dtype=np.float32),
        "heuristic": np.asarray(heuristic_list, dtype=np.float32),
        "game_ids": np.asarray(game_ids, dtype=np.int64),
        "outcomes": np.asarray(outcomes, dtype=np.float32),
        "margins": np.asarray(margins, dtype=np.float32),
    }


def _split_by_game(game_ids: np.ndarray, seed: int):
    unique = np.unique(game_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_test = max(1, int(len(unique) * 0.15))
    n_val = max(1, int(len(unique) * 0.15))
    test_set = set(unique[:n_test].tolist())
    val_set = set(unique[n_test : n_test + n_val].tolist())
    test_mask = np.isin(game_ids, list(test_set))
    val_mask = np.isin(game_ids, list(val_set))
    train_mask = ~(test_mask | val_mask)
    return train_mask, val_mask, test_mask


def _train_torch_value_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    m_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    margin_weight: float,
    seed: int,
) -> tuple[nn.Module, dict[str, float]]:
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    xt = torch.from_numpy(x_train)
    yt = torch.from_numpy(y_train)
    mt = torch.from_numpy(m_train / 15.0)
    xv = torch.from_numpy(x_val)

    best_brier = float("inf")
    best_state = None
    best_metrics = {}
    rng = np.random.default_rng(seed)

    for _epoch in range(epochs):
        model.train()
        perm = rng.permutation(len(x_train))
        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            logits = model(xt[idx]).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(logits, yt[idx])
            # Mild margin alignment keeps ordering sharp in near-decided states.
            margin_loss = F.smooth_l1_loss(torch.tanh(logits * 0.5), mt[idx].clamp(-1.0, 1.0))
            loss = bce + margin_weight * margin_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(xv).squeeze(-1).numpy()
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30.0, 30.0)))
        brier = float(np.mean((val_probs - y_val) ** 2))
        if brier < best_brier:
            best_brier = brier
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "val_auc": _binary_auc(y_val, val_logits),
                "val_brier": brier,
                "val_acc": float(((val_probs >= 0.5) == y_val).mean()),
            }

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, best_metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pp-games", type=int, default=300)
    p.add_argument("--pf-games", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--out-dir", type=Path, default=Path("runs/64-selfplay-planner-value"))
    p.add_argument("--epochs", type=int, default=35)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "selfplay_dataset.npz"
    if cache_path.exists():
        print(f"Loading cached dataset from {cache_path}")
        raw = dict(np.load(cache_path))
    else:
        print(f"Collecting {args.pp_games} P-vs-P + {args.pf_games} P-vs-F games ...")
        raw = collect_self_play_states(
            num_pp_games=args.pp_games,
            num_pf_games=args.pf_games,
            seed=args.seed,
        )
        np.savez_compressed(cache_path, **raw)
        print(f"Saved dataset cache -> {cache_path}")

    x = raw["features"].astype(np.float32)
    y = raw["outcomes"].astype(np.float32)
    m = raw["margins"].astype(np.float32)
    heur = raw["heuristic"].astype(np.float32)
    gids = raw["game_ids"]

    train_mask, val_mask, test_mask = _split_by_game(gids, seed=args.seed)
    print(
        f"Split rows: train={int(train_mask.sum()):,} "
        f"val={int(val_mask.sum()):,} test={int(test_mask.sum()):,}"
    )

    mean = x[train_mask].mean(axis=0)
    std = x[train_mask].std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    x_norm = ((x - mean) / std).astype(np.float32)

    # Heuristic baseline on test split (calibrated via 1D logistic slope on val).
    heur_val_auc = _binary_auc(y[val_mask], heur[val_mask])
    heur_test_auc = _binary_auc(y[test_mask], heur[test_mask])
    print(f"Heuristic V2 leaf AUC: val={heur_val_auc:.5f}, test={heur_test_auc:.5f}")

    # 1. Standardized Linear Win-Logit Model
    lin_net = nn.Linear(NUM_PLANNER_FEATURES, 1)
    lin_net, lin_val = _train_torch_value_model(
        lin_net,
        x_norm[train_mask],
        y[train_mask],
        m[train_mask],
        x_norm[val_mask],
        y[val_mask],
        epochs=args.epochs,
        batch_size=512,
        lr=3e-3,
        weight_decay=1e-3,
        margin_weight=0.15,
        seed=args.seed,
    )
    with torch.no_grad():
        lin_test_logits = lin_net(torch.from_numpy(x_norm[test_mask])).squeeze(-1).numpy()
    lin_test_probs = 1.0 / (1.0 + np.exp(-np.clip(lin_test_logits, -30.0, 30.0)))
    lin_test_auc = _binary_auc(y[test_mask], lin_test_logits)
    lin_test_brier = float(np.mean((lin_test_probs - y[test_mask]) ** 2))
    print(
        f"Linear value model: val_auc={lin_val['val_auc']:.5f} val_brier={lin_val['val_brier']:.5f} | "
        f"test_auc={lin_test_auc:.5f} test_brier={lin_test_brier:.5f}"
    )

    lin_weights = lin_net.weight.detach().squeeze(0).numpy().tolist()
    lin_bias = float(lin_net.bias.detach().item())
    lin_payload = {
        "kind": "linear",
        "feature_names": list(PLANNER_FEATURE_NAMES),
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
        "weights": [float(w) for w in lin_weights],
        "bias": lin_bias,
        "output_scale": 25.0,
        "metrics": {
            "heuristic_val_auc": heur_val_auc,
            "heuristic_test_auc": heur_test_auc,
            **lin_val,
            "test_auc": lin_test_auc,
            "test_brier": lin_test_brier,
        },
    }
    lin_path = args.out_dir / "value_linear.json"
    lin_path.write_text(json.dumps(lin_payload, indent=2), encoding="utf-8")

    # Print top learned standardized feature weights for interpretability.
    ranked_w = sorted(
        zip(PLANNER_FEATURE_NAMES, lin_weights),
        key=lambda item: -abs(item[1]),
    )
    print("Top standardized linear weights:")
    for name, w in ranked_w[:15]:
        print(f"  {name:28s} {w:+.4f}")

    # 2. Compact Pure-NumPy ReLU MLP (33 -> 64 -> 32 -> 1)
    mlp_net = nn.Sequential(
        nn.Linear(NUM_PLANNER_FEATURES, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    mlp_net, mlp_val = _train_torch_value_model(
        mlp_net,
        x_norm[train_mask],
        y[train_mask],
        m[train_mask],
        x_norm[val_mask],
        y[val_mask],
        epochs=args.epochs,
        batch_size=512,
        lr=2e-3,
        weight_decay=3e-3,
        margin_weight=0.15,
        seed=args.seed + 1,
    )
    with torch.no_grad():
        mlp_test_logits = mlp_net(torch.from_numpy(x_norm[test_mask])).squeeze(-1).numpy()
    mlp_test_probs = 1.0 / (1.0 + np.exp(-np.clip(mlp_test_logits, -30.0, 30.0)))
    mlp_test_auc = _binary_auc(y[test_mask], mlp_test_logits)
    mlp_test_brier = float(np.mean((mlp_test_probs - y[test_mask]) ** 2))
    print(
        f"MLP value model:    val_auc={mlp_val['val_auc']:.5f} val_brier={mlp_val['val_brier']:.5f} | "
        f"test_auc={mlp_test_auc:.5f} test_brier={mlp_test_brier:.5f}"
    )

    mlp_layers = []
    for mod in mlp_net:
        if isinstance(mod, nn.Linear):
            mlp_layers.append(
                {
                    "weight": mod.weight.detach().numpy().astype(float).tolist(),
                    "bias": mod.bias.detach().numpy().astype(float).tolist(),
                }
            )
    mlp_payload = {
        "kind": "mlp",
        "feature_names": list(PLANNER_FEATURE_NAMES),
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
        "layers": mlp_layers,
        "output_scale": 25.0,
        "metrics": {
            "heuristic_val_auc": heur_val_auc,
            "heuristic_test_auc": heur_test_auc,
            **mlp_val,
            "test_auc": mlp_test_auc,
            "test_brier": mlp_test_brier,
        },
    }
    mlp_path = args.out_dir / "value_mlp.json"
    mlp_path.write_text(json.dumps(mlp_payload, indent=2), encoding="utf-8")
    print(f"Wrote {lin_path} and {mlp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

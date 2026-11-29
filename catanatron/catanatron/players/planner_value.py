"""Hidden-information-safe 33-feature strategic state representation & fast NumPy leaf models.

Every feature depends strictly on:
- public board, ports, tiles, robber, and player counters,
- public balanced-dice controller probabilities, and
- the acting player's own private hand, own dev cards, and own actual VPs.

Opponent resource composition, opponent hidden dev card types, opponent hidden
VP cards, and development-deck ordering are never read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from catanatron.models.enums import CITY, RESOURCES, SETTLEMENT
from catanatron.models.player import Color
from catanatron.state_functions import (
    get_actual_victory_points,
    get_dev_cards_in_hand,
    get_enemy_colors,
    get_longest_road_length,
    get_played_dev_cards,
    get_player_buildings,
    get_visible_victory_points,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)

if TYPE_CHECKING:
    from catanatron.game import Game

PLANNER_FEATURE_NAMES: tuple[str, ...] = (
    "vp_diff",
    "vp_diff_late",
    "my_vp_progress",
    "opp_vp_threat",
    "prod_diff_wood",
    "prod_diff_brick",
    "prod_diff_sheep",
    "prod_diff_wheat",
    "prod_diff_ore",
    "prod_diff_late_decay",
    "variety_diff",
    "missing_wheat_or_ore_diff",
    "owned_tiles_diff",
    "city_upgrade_headroom_diff",
    "my_2to1_port_synergy",
    "opp_2to1_port_synergy",
    "port_count_2to1_diff",
    "port_3to1_synergy_diff",
    "my_best_0_road",
    "my_best_1_road",
    "opp_expansion",
    "open_sites_diff",
    "has_road_diff",
    "road_race_progress",
    "has_army_diff",
    "army_race_progress",
    "my_knights_in_hand",
    "my_power_devs_in_hand",
    "opp_num_devs",
    "my_safe_cards",
    "my_build_readiness",
    "my_discard_risk",
    "opp_safe_cards",
)

NUM_PLANNER_FEATURES = len(PLANNER_FEATURE_NAMES)


def _best_city_upgrade_yield(game: "Game", color: Color) -> float:
    """Best effective pip yield among existing settlements if cities remain."""
    state = game.state
    key = player_key(state, color)
    if state.player_state[f"{key}_CITIES_AVAILABLE"] <= 0:
        return 0.0
    settlements = get_player_buildings(state, color, SETTLEMENT)
    if not settlements:
        return 0.0
    catan_map = state.board.map
    robber_tile = catan_map.tiles[state.board.robber_coordinate]
    best = 0.0
    for node_id in settlements:
        node_yield = sum(
            (
                0.0
                if tile == robber_tile or tile.resource is None
                else (6 - abs(7 - tile.number)) / 36.0
            )
            for tile in catan_map.adjacent_tiles[node_id]
        )
        if node_yield > best:
            best = node_yield
    return best


def extract_colonist_1v1_features(
    game: "Game",
    color: Color,
    *,
    is_end_of_turn: bool = True,
    cached_p7: float | None = None,
) -> np.ndarray:
    """Extract the 33-dim hidden-information-safe strategic feature vector."""
    from catanatron.players.colonist_planner import (
        _effective_production_by_resource,
        _expansion_metrics,
        _own_hand_readiness,
        _public_seven_probability,
    )

    state = game.state
    my_vps = float(get_actual_victory_points(state, color))
    enemies = list(get_enemy_colors(state.colors, color))
    opp_color = enemies[0] if enemies else None
    opp_vps = float(get_visible_victory_points(state, opp_color)) if opp_color else 0.0

    max_vps = max(my_vps, opp_vps)
    vp_diff = my_vps - opp_vps
    vp_diff_late = vp_diff * max(0.0, max_vps - 10.0) / 5.0
    my_vp_progress = my_vps / 15.0
    opp_vp_threat = max(0.0, opp_vps - 11.0) / 4.0

    # Production & variety
    my_prod = _effective_production_by_resource(game, color, consider_robber=True)
    my_total_prod = sum(my_prod.values())
    my_variety = float(sum(1 for r in RESOURCES if my_prod[r] > 0.0))

    if opp_color is not None:
        opp_prod = _effective_production_by_resource(
            game, opp_color, consider_robber=True
        )
        opp_total_prod = sum(opp_prod.values())
        opp_variety = float(sum(1 for r in RESOURCES if opp_prod[r] > 0.0))
    else:
        opp_prod = {r: 0.0 for r in RESOURCES}
        opp_total_prod = 0.0
        opp_variety = 0.0

    prod_diff_late_decay = (my_total_prod - opp_total_prod) * (max_vps / 15.0)
    missing_wo_me = (1.0 if my_prod["WHEAT"] <= 0.0 else 0.0) + (
        1.0 if my_prod["ORE"] <= 0.0 else 0.0
    )
    missing_wo_opp = (
        (1.0 if opp_prod["WHEAT"] <= 0.0 else 0.0)
        + (1.0 if opp_prod["ORE"] <= 0.0 else 0.0)
        if opp_color is not None
        else 0.0
    )

    my_buildings = state.buildings_by_color[color]
    my_tiles = set()
    for node_id in my_buildings[SETTLEMENT] + my_buildings[CITY]:
        my_tiles.update(state.board.map.adjacent_tiles[node_id])
    opp_tiles = set()
    if opp_color is not None:
        opp_buildings = state.buildings_by_color[opp_color]
        for node_id in opp_buildings[SETTLEMENT] + opp_buildings[CITY]:
            opp_tiles.update(state.board.map.adjacent_tiles[node_id])
    owned_tiles_diff = (len(my_tiles) - len(opp_tiles)) / 10.0

    city_headroom_diff = _best_city_upgrade_yield(game, color) - (
        _best_city_upgrade_yield(game, opp_color) if opp_color is not None else 0.0
    )

    # Ports
    my_ports = state.board.get_player_port_resources(color)
    opp_ports = state.board.get_player_port_resources(opp_color) if opp_color else set()
    my_2to1_syn = sum(my_prod[r] for r in RESOURCES if r in my_ports)
    opp_2to1_syn = sum(opp_prod[r] for r in RESOURCES if r in opp_ports)
    my_2to1_cnt = sum(1 for r in RESOURCES if r in my_ports)
    opp_2to1_cnt = sum(1 for r in RESOURCES if r in opp_ports)
    port_3to1_diff = ((0.3 + my_total_prod) if None in my_ports else 0.0) - (
        (0.3 + opp_total_prod) if None in opp_ports else 0.0
    )

    # Expansion
    my_key = player_key(state, color)
    my_setts_left = state.player_state[f"{my_key}_SETTLEMENTS_AVAILABLE"]
    my_best_0, my_best_1, my_num_0 = _expansion_metrics(
        game, color, my_prod, my_ports
    )
    if opp_color is not None:
        opp_key = player_key(state, opp_color)
        opp_setts_left = state.player_state[f"{opp_key}_SETTLEMENTS_AVAILABLE"]
        opp_best_0, opp_best_1, opp_num_0 = _expansion_metrics(
            game, opp_color, opp_prod, opp_ports
        )
        opp_expansion = opp_best_0 + 0.5 * opp_best_1
        open_sites_diff = float(
            min(my_num_0, my_setts_left, 3) - min(opp_num_0, opp_setts_left, 3)
        )
    else:
        opp_key = None
        opp_expansion = 0.0
        open_sites_diff = float(min(my_num_0, my_setts_left, 3))

    # Road & Army races
    my_has_road = bool(state.player_state[f"{my_key}_HAS_ROAD"])
    my_road_len = get_longest_road_length(state, color)
    my_roads_left = state.player_state[f"{my_key}_ROADS_AVAILABLE"]
    opp_has_road = bool(state.player_state[f"{opp_key}_HAS_ROAD"]) if opp_key else False
    opp_road_len = get_longest_road_length(state, opp_color) if opp_color else 0

    if not my_has_road:
        road_target = max(5, opp_road_len + 1)
        needed = road_target - my_road_len
        if 0 < needed <= my_roads_left:
            mult = 1.6 if opp_has_road else 1.0
            road_progress = (
                2.0 * mult if needed == 1 else (0.8 * mult if needed == 2 else 0.15 * my_road_len)
            )
        else:
            road_progress = 0.0
    else:
        road_progress = 0.4 * min(max(my_road_len - opp_road_len, 0), 3)

    my_has_army = bool(state.player_state[f"{my_key}_HAS_ARMY"])
    my_played_knights = get_played_dev_cards(state, color, "KNIGHT")
    opp_has_army = bool(state.player_state[f"{opp_key}_HAS_ARMY"]) if opp_key else False
    opp_played_knights = (
        get_played_dev_cards(state, opp_color, "KNIGHT") if opp_color else 0
    )
    if not my_has_army:
        army_target = max(3, opp_played_knights + 1)
        needed_k = army_target - my_played_knights
        mult = 1.6 if opp_has_army else 1.0
        army_progress = (
            2.0 * mult
            if needed_k == 1
            else (0.8 * mult if needed_k == 2 else 0.25 * my_played_knights)
        )
    else:
        army_progress = 0.45 * min(max(my_played_knights - opp_played_knights, 0), 3)

    # Dev cards
    my_knights = float(get_dev_cards_in_hand(state, color, "KNIGHT"))
    my_yop = float(get_dev_cards_in_hand(state, color, "YEAR_OF_PLENTY"))
    my_mono = float(get_dev_cards_in_hand(state, color, "MONOPOLY"))
    my_rb = float(get_dev_cards_in_hand(state, color, "ROAD_BUILDING"))
    rb_scale = 1.0 if my_roads_left >= 2 else (0.5 if my_roads_left == 1 else 0.0)
    my_power_devs = my_yop + my_mono + rb_scale * my_rb
    opp_devs = float(player_num_dev_cards(state, opp_color)) if opp_color else 0.0

    # Hand, readiness, and Colonist 1v1 discard risk
    num_own_cards = player_num_resource_cards(state, color)
    discard_limit = int(getattr(state, "discard_limit", 7))
    my_safe_cards = min(num_own_cards, discard_limit) + 0.25 * max(
        0, num_own_cards - discard_limit
    )
    my_readiness = _own_hand_readiness(game, color)
    if (
        is_end_of_turn
        and num_own_cards > discard_limit
        and not state.is_initial_build_phase
    ):
        p7 = (
            cached_p7
            if cached_p7 is not None
            else (
                _public_seven_probability(game, opp_color)
                if opp_color is not None
                else (1.0 / 6.0)
            )
        )
        my_discard_risk = float(num_own_cards // 2) * (p7 / (1.0 / 6.0))
    else:
        my_discard_risk = 0.0

    opp_safe_cards = (
        float(min(player_num_resource_cards(state, opp_color), discard_limit))
        if opp_color is not None
        else 0.0
    )

    return np.array(
        [
            vp_diff,
            vp_diff_late,
            my_vp_progress,
            opp_vp_threat,
            my_prod["WOOD"] - opp_prod["WOOD"],
            my_prod["BRICK"] - opp_prod["BRICK"],
            my_prod["SHEEP"] - opp_prod["SHEEP"],
            my_prod["WHEAT"] - opp_prod["WHEAT"],
            my_prod["ORE"] - opp_prod["ORE"],
            prod_diff_late_decay,
            my_variety - opp_variety,
            missing_wo_me - missing_wo_opp,
            owned_tiles_diff,
            city_headroom_diff,
            my_2to1_syn,
            opp_2to1_syn,
            float(my_2to1_cnt - opp_2to1_cnt),
            port_3to1_diff,
            my_best_0,
            my_best_1,
            opp_expansion,
            open_sites_diff,
            float(int(my_has_road) - int(opp_has_road)),
            road_progress,
            float(int(my_has_army) - int(opp_has_army)),
            army_progress,
            my_knights,
            my_power_devs,
            opp_devs,
            my_safe_cards,
            my_readiness,
            my_discard_risk,
            opp_safe_cards,
        ],
        dtype=np.float64,
    )


class LearnedPlannerValueModel:
    """Fast pure-NumPy calibrated value model over the 33 strategic features.

    Supports both ``linear`` (logistic win-logit / ridge VP-margin blend) and
    ``mlp`` (standardized 2-layer ReLU MLP) JSON checkpoints.
    """

    def __init__(self, payload: dict) -> None:
        features = tuple(payload.get("feature_names", ()))
        if features != PLANNER_FEATURE_NAMES:
            raise ValueError("Learned planner value model feature schema mismatch")
        self.kind = str(payload["kind"])
        self.mean = np.asarray(payload["mean"], dtype=np.float64)
        self.std = np.asarray(payload["std"], dtype=np.float64)
        self.scale = float(payload.get("output_scale", 25.0))
        if self.kind == "linear":
            self.weights = np.asarray(payload["weights"], dtype=np.float64)
            self.bias = float(payload["bias"])
            self.layers = None
        elif self.kind == "mlp":
            self.layers = [
                (
                    np.asarray(layer["weight"], dtype=np.float64),
                    np.asarray(layer["bias"], dtype=np.float64),
                )
                for layer in payload["layers"]
            ]
            self.weights = None
            self.bias = 0.0
        else:
            raise ValueError(f"Unsupported learned planner value kind: {self.kind!r}")

    @classmethod
    def load(cls, path: str | Path) -> "LearnedPlannerValueModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload)

    def score_features(self, features: np.ndarray) -> float:
        x = (features - self.mean) / self.std
        if self.kind == "linear":
            assert self.weights is not None
            return float(self.scale * (float(np.dot(x, self.weights)) + self.bias))
        assert self.layers is not None
        h = x
        for idx, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if idx < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return float(self.scale * float(h[0]))

    def make_leaf_fn(self) -> Callable[..., float]:
        from catanatron.players.colonist_planner import TERMINAL_WIN_SCORE

        def _leaf(
            game: "Game",
            color: Color,
            *,
            is_end_of_turn: bool = True,
            cached_p7: float | None = None,
        ) -> float:
            winner = game.winning_color()
            if winner is not None:
                return TERMINAL_WIN_SCORE if winner == color else -TERMINAL_WIN_SCORE
            if get_actual_victory_points(game.state, color) >= game.vps_to_win:
                return TERMINAL_WIN_SCORE
            feats = extract_colonist_1v1_features(
                game, color, is_end_of_turn=is_end_of_turn, cached_p7=cached_p7
            )
            return self.score_features(feats)

        return _leaf

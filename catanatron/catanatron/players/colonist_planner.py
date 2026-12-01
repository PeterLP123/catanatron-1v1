"""Hidden-information-safe Colonist 1v1 leaf evaluator, opening minimax, and beam planner.

Every evaluation and simulated transition depends strictly on:
- public board and bank state,
- public player counters (visible VPs, total hand/dev counts, played cards,
  longest road, available pieces),
- public balanced-dice controller state,
- public chronological action history (ignoring opponent discard identities), and
- the acting player's own private hand, own dev cards, and own actual VPs.

Opponent resource composition, opponent hidden dev-card identities, opponent
hidden VP cards, and development-deck ordering are never read or exposed.
"""

from __future__ import annotations

import functools
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from catanatron.features import get_node_production
from catanatron.models.board import STATIC_GRAPH
from catanatron.models.decks import CITY_COST_FREQDECK, SETTLEMENT_COST_FREQDECK
from catanatron.models.enums import (
    CITY,
    DEVELOPMENT_CARDS,
    RESOURCES,
    SETTLEMENT,
    VICTORY_POINT,
    Action,
    ActionPrompt,
    ActionType,
)
from catanatron.models.map import number_probability
from catanatron.models.player import Color, Player
from catanatron.players.public_belief import (
    OpponentHandBelief,
    estimate_opponent_hand_belief,
)
from catanatron.players.tree_search_utils import _prepare_balanced_controller
from catanatron.players.visible_chance_puct import (
    public_unseen_development_distribution,
)
from catanatron.state_functions import (
    get_actual_victory_points,
    get_dev_cards_in_hand,
    get_enemy_colors,
    get_largest_army,
    get_longest_road_length,
    get_played_dev_cards,
    get_player_buildings,
    get_player_freqdeck,
    get_visible_victory_points,
    maintain_largest_army,
    player_key,
    player_num_dev_cards,
    player_num_resource_cards,
)

if TYPE_CHECKING:
    from catanatron.game import Game


# Exact-win deterministic score (dominates every non-terminal evaluation).
TERMINAL_WIN_SCORE = 1_000_000.0
# Finite immediate-win utility used inside public-belief chance expectations
# (e.g., buying a dev card at 14 actual VP) so a low-probability VP draw does
# not blindly override a strong guaranteed VP play.
CHANCE_WIN_UTILITY = 220.0

# In 15-VP Colonist 1v1 (no player trading), Ore and Wheat are the city/dev
# bottleneck required to close out 15 points.
RESOURCE_PRODUCTION_WEIGHTS = {
    "WOOD": 1.00,
    "BRICK": 1.00,
    "SHEEP": 0.90,
    "WHEAT": 1.15,
    "ORE": 1.12,
}

# Causal self-play-informed presets (all monotonic signs preserved to avoid
# offline confounding while reflecting true 15-VP OWS / Army / endgame dynamics).
LEAF_WEIGHT_PRESETS: dict[str, dict[str, object]] = {
    "default": {
        "resource_weights": RESOURCE_PRODUCTION_WEIGHTS,
        "prod_weight": 32.0,
        "prod_decay_start": 8,
        "prod_decay_slope": 0.08,
        "prod_decay_floor": 0.35,
        "vp_endgame_slope": 1.5,
        "army_mult": 1.0,
        "knight_in_hand": 1.9,
        "port_mult": 1.0,
    },
    "ows": {
        "resource_weights": {
            "WOOD": 0.75,
            "BRICK": 0.95,
            "SHEEP": 0.92,
            "WHEAT": 1.25,
            "ORE": 1.48,
        },
        "prod_weight": 44.0,
        "prod_decay_start": 6,
        "prod_decay_slope": 0.095,
        "prod_decay_floor": 0.22,
        "vp_endgame_slope": 2.2,
        "army_mult": 1.45,
        "knight_in_hand": 2.6,
        "port_mult": 1.15,
    },
}

# Precomputed static graph adjacency to avoid NetworkX overhead in hot loops.
_NODE_NEIGHBORS: dict[int, tuple[int, ...]] = {
    node_id: tuple(STATIC_GRAPH.neighbors(node_id)) for node_id in STATIC_GRAPH.nodes()
}

# Deterministic actions that depend strictly on public state + own cards.
PLANNER_DETERMINISTIC_ACTIONS = frozenset(
    {
        ActionType.END_TURN,
        ActionType.BUILD_SETTLEMENT,
        ActionType.BUILD_ROAD,
        ActionType.BUILD_CITY,
        ActionType.PLAY_YEAR_OF_PLENTY,
        ActionType.PLAY_ROAD_BUILDING,
        ActionType.MARITIME_TRADE,
        ActionType.DISCARD_RESOURCE,
    }
)


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


@functools.lru_cache(maxsize=64)
def _node_to_port_resource(catan_map) -> dict[int, str | None]:
    mapping: dict[int, str | None] = {}
    for port_res, port_nodes in catan_map.port_nodes.items():
        for node_id in port_nodes:
            mapping[node_id] = port_res
    return mapping


def _public_roll_probabilities(game: "Game", roller_color: Color) -> dict[int, float]:
    """Exact public conditional roll probabilities for totals 2..12."""
    controller = getattr(game.state, "dice_controller", None)
    if getattr(game.state, "dice_mode", "uniform") != "balanced" or controller is None:
        return {total: number_probability(total) for total in range(2, 13)}
    prepared = _prepare_balanced_controller(controller.copy(), roller_color)
    total_weight = prepared._get_total_probability_weight()
    if total_weight <= 0:
        return {total: number_probability(total) for total in range(2, 13)}
    return {
        deck.total_dice: float(deck.probability_weighting / total_weight)
        for deck in prepared.weighted_dice_deck
    }


def _public_seven_probability(game: "Game", roller_color: Color) -> float:
    """Return the exact public probability that ``roller_color`` rolls a 7 next."""
    return max(0.0, min(1.0, _public_roll_probabilities(game, roller_color).get(7, 1.0 / 6.0)))


def _determinize_opponent_public_state(
    game: "Game", viewer_color: Color, opp_belief: OpponentHandBelief
) -> "Game":
    """Return a copy where ALL hidden opponent state is overwritten strictly from public belief."""
    sim = game.copy()
    state = sim.state
    enemies = list(get_enemy_colors(state.colors, viewer_color))
    if not enemies:
        return sim
    opp_color = enemies[0]
    opp_key = player_key(state, opp_color)

    # 1. Allocate integer opponent hand strictly from opp_belief summing to opp_total.
    total = int(opp_belief.total_cards)
    floors = {r: int(opp_belief.expected[r]) for r in RESOURCES}
    remainder = total - sum(floors.values())
    if remainder > 0:
        fracs = sorted(
            RESOURCES,
            key=lambda r: (-(opp_belief.expected[r] - floors[r]), r),
        )
        for r in fracs[:remainder]:
            floors[r] += 1
    elif remainder < 0:
        # Defensive clamp in case of float rounding edge cases.
        for r in sorted(RESOURCES, key=lambda res: (-floors[res], res)):
            while remainder < 0 and floors[r] > 0:
                floors[r] -= 1
                remainder += 1
    for r in RESOURCES:
        state.player_state[f"{opp_key}_{r}_IN_HAND"] = floors[r]

    # 2. Wipe opponent hidden dev identities and hidden VPs while keeping public count.
    public_devs = player_num_dev_cards(state, opp_color)
    for card in DEVELOPMENT_CARDS:
        state.player_state[f"{opp_key}_{card}_IN_HAND"] = 0
    state.player_state[f"{opp_key}_KNIGHT_IN_HAND"] = public_devs
    state.player_state[f"{opp_key}_KNIGHT_OWNED_AT_START"] = False
    state.player_state[f"{opp_key}_MONOPOLY_OWNED_AT_START"] = False
    state.player_state[f"{opp_key}_YEAR_OF_PLENTY_OWNED_AT_START"] = False
    state.player_state[f"{opp_key}_ROAD_BUILDING_OWNED_AT_START"] = False
    state.player_state[f"{opp_key}_ACTUAL_VICTORY_POINTS"] = state.player_state[
        f"{opp_key}_VICTORY_POINTS"
    ]
    # Canonicalize unseen deck ordering so it never leaks.
    state.development_listdeck = sorted(state.development_listdeck)
    return sim


def _evaluate_opponent_turn_expectimax(
    end_game: "Game",
    viewer_color: Color,
    opp_belief: OpponentHandBelief,
    opp_roll_probs: dict[int, float],
) -> float:
    """Fast 1-opponent-turn public-belief expectimax over top balanced-dice rolls."""
    from catanatron.apply_action import yield_resources
    from catanatron.models.actions import (
        city_possibilities,
        road_building_possibilities,
        settlement_possibilities,
    )
    from catanatron.models.decks import freqdeck_subtract
    from catanatron.state_functions import player_freqdeck_add

    enemies = list(get_enemy_colors(end_game.state.colors, viewer_color))
    if not enemies:
        return colonist_1v1_leaf_value(end_game, viewer_color, is_end_of_turn=True)
    opp_color = enemies[0]

    base = _determinize_opponent_public_state(end_game, viewer_color, opp_belief)
    if base.state.current_color() == viewer_color:
        end_act = Action(viewer_color, ActionType.END_TURN, None)
        base.execute(end_act, validate_action=False)

    p7 = opp_roll_probs.get(7, 0.0)
    non_seven = sorted(
        ((t, p) for t, p in opp_roll_probs.items() if t != 7 and p > 0.0),
        key=lambda item: (-item[1], item[0]),
    )[:4]

    total_prob = sum(p for _, p in non_seven) + p7
    if total_prob <= 0.0:
        return colonist_1v1_leaf_value(end_game, viewer_color, is_end_of_turn=True)

    expected_val = 0.0

    # 1. Top-4 non-7 rolls: apply exact public resource yield + opponent greedy 1-ply reply.
    for roll_total, prob in non_seven:
        rolled = base.copy()
        payout, _ = yield_resources(
            rolled.state.board, rolled.state.resource_freqdeck, roll_total
        )
        for p_color, freqdeck in payout.items():
            player_freqdeck_add(rolled.state, p_color, freqdeck)
            rolled.state.resource_freqdeck = freqdeck_subtract(
                rolled.state.resource_freqdeck, freqdeck
            )

        # Evaluate opponent's best single board-changing reply (city, settlement, road, or pass).
        worst_for_me = colonist_1v1_leaf_value(
            rolled, viewer_color, is_end_of_turn=False
        )
        opp_candidates = [
            *city_possibilities(rolled.state, opp_color),
            *settlement_possibilities(rolled.state, opp_color),
            *road_building_possibilities(rolled.state, opp_color)[:6],
        ]
        for opp_act in opp_candidates:
            reply = rolled.copy()
            reply.execute(opp_act, validate_action=False)
            if (
                reply.winning_color() == opp_color
                or get_visible_victory_points(reply.state, opp_color)
                >= reply.vps_to_win
            ):
                worst_for_me = -CHANCE_WIN_UTILITY
                break
            val = colonist_1v1_leaf_value(reply, viewer_color, is_end_of_turn=False)
            if val < worst_for_me:
                worst_for_me = val

        expected_val += (prob / total_prob) * worst_for_me

    # 2. Roll 7 outcome: opponent blocks our best tile + own >discard_limit penalty.
    if p7 > 0.0:
        seven_state = base.copy()
        # Move robber to our highest-weighted-production tile (if opponent can rob us).
        my_nodes = (
            seven_state.state.buildings_by_color[viewer_color][SETTLEMENT]
            + seven_state.state.buildings_by_color[viewer_color][CITY]
        )
        catan_map = seven_state.state.board.map
        opp_nodes = set(
            seven_state.state.buildings_by_color[opp_color][SETTLEMENT]
            + seven_state.state.buildings_by_color[opp_color][CITY]
        )
        best_block_coord = seven_state.state.board.robber_coordinate
        best_block_impact = -1.0
        for coord, tile in catan_map.land_tiles.items():
            if coord == seven_state.state.board.robber_coordinate or tile.resource is None:
                continue
            tile_nodes = set(tile.nodes.values())
            if tile_nodes & opp_nodes:
                continue
            impact = 0.0
            for n in my_nodes:
                if n in tile_nodes:
                    mult = 2.0 if n in seven_state.state.buildings_by_color[viewer_color][CITY] else 1.0
                    impact += mult * number_probability(tile.number) * RESOURCE_PRODUCTION_WEIGHTS[tile.resource]
            if impact > best_block_impact:
                best_block_impact = impact
                best_block_coord = coord
        seven_state.state.board.robber_coordinate = best_block_coord
        seven_val = colonist_1v1_leaf_value(
            seven_state, viewer_color, is_end_of_turn=False
        )
        discard_limit = int(getattr(seven_state.state, "discard_limit", 7))
        own_cards = player_num_resource_cards(seven_state.state, viewer_color)
        if own_cards > discard_limit:
            seven_val -= 1.65 * (own_cards // 2)
        expected_val += (p7 / total_prob) * seven_val

    return expected_val


def _effective_production_by_resource(
    game: "Game", color: Color, *, consider_robber: bool = True
) -> dict[str, float]:
    """Per-resource expected yield per roll for ``color`` (public board only)."""
    board = game.state.board
    catan_map = board.map
    robber_coord = board.robber_coordinate if consider_robber else None
    settlements = get_player_buildings(game.state, color, SETTLEMENT)
    cities = get_player_buildings(game.state, color, CITY)
    result = {}
    for resource in RESOURCES:
        prod = 0.0
        for node_id in settlements:
            prod += get_node_production(catan_map, node_id, resource, robber_coord)
        for node_id in cities:
            prod += 2.0 * get_node_production(
                catan_map, node_id, resource, robber_coord
            )
        result[resource] = prod
    return result


def _port_synergy_value(
    ports: set, production_by_resource: dict[str, float]
) -> float:
    """Value owned 2:1 and 3:1 ports based on matching resource production."""
    value = 0.0
    total_prod = sum(production_by_resource.values())
    if None in ports:
        value += 1.6 + 4.5 * total_prod
    for resource in RESOURCES:
        if resource in ports:
            value += 1.1 + 16.0 * production_by_resource[resource]
    return value


def _node_quality(
    game: "Game",
    node_id: int,
    existing_prod: dict[str, float],
    existing_ports: set,
) -> float:
    """Fast public score of a candidate settlement intersection."""
    catan_map = game.state.board.map
    node_prod = catan_map.node_production[node_id]
    score = 0.0
    for resource, prob in node_prod.items():
        if prob <= 0:
            continue
        weight = RESOURCE_PRODUCTION_WEIGHTS[resource]
        scarcity_bonus = 1.35 if existing_prod.get(resource, 0.0) == 0.0 else 1.0
        score += prob * weight * scarcity_bonus
    port_lookup = _node_to_port_resource(catan_map)
    if node_id in port_lookup:
        port_res = port_lookup[node_id]
        if port_res not in existing_ports:
            if port_res is None:
                score += 0.06
            else:
                score += 0.03 + 0.35 * existing_prod.get(port_res, 0.0)
    return score


def _expansion_metrics(
    game: "Game",
    color: Color,
    production_by_resource: dict[str, float],
    ports: set,
) -> tuple[float, float, int]:
    """Compute (best_0_road_quality, best_1_road_quality, num_0_road_sites)."""
    state = game.state
    key = player_key(state, color)
    if state.player_state[f"{key}_SETTLEMENTS_AVAILABLE"] <= 0:
        return 0.0, 0.0, 0

    board = state.board
    buildable_0 = board.buildable_node_ids(color)
    best_0 = (
        max(
            (
                _node_quality(game, node_id, production_by_resource, ports)
                for node_id in buildable_0
            ),
            default=0.0,
        )
        if buildable_0
        else 0.0
    )

    board_buildable = board.board_buildable_ids
    zero_nodes: set[int] = set()
    for component in board.connected_components[color]:
        zero_nodes.update(component)

    one_road_buildable: set[int] = set()
    buildings = board.buildings
    roads = board.roads
    for node_id in zero_nodes:
        building = buildings.get(node_id)
        if building is not None and building[0] != color:
            continue
        for neighbor in _NODE_NEIGHBORS[node_id]:
            if neighbor in zero_nodes:
                continue
            if roads.get((node_id, neighbor)) is not None:
                continue
            if neighbor in board_buildable:
                one_road_buildable.add(neighbor)

    best_1 = (
        max(
            (
                _node_quality(game, node_id, production_by_resource, ports)
                for node_id in one_road_buildable
            ),
            default=0.0,
        )
        if one_road_buildable
        else 0.0
    )
    return best_0, best_1, len(buildable_0)


def _own_hand_readiness(game: "Game", color: Color) -> float:
    """Port-aware affordability progress toward an eligible city or settlement."""
    state = game.state
    if state.is_initial_build_phase:
        return 0.0
    key = player_key(state, color)
    costs = []
    if (
        state.buildings_by_color[color][SETTLEMENT]
        and state.player_state[f"{key}_CITIES_AVAILABLE"] > 0
    ):
        costs.append(CITY_COST_FREQDECK)
    if state.player_state[f"{key}_SETTLEMENTS_AVAILABLE"] > 0 and (
        state.board.buildable_node_ids(color)
    ):
        costs.append(SETTLEMENT_COST_FREQDECK)
    if not costs:
        return 0.0

    hand = get_player_freqdeck(state, color)
    ports = state.board.get_player_port_resources(color)
    rates = [
        2 if resource in ports else 3 if None in ports else 4 for resource in RESOURCES
    ]
    best = 0.0
    for cost in costs:
        missing = sum(max(needed - held, 0) for held, needed in zip(hand, cost))
        trades = sum(
            max(held - needed, 0) // rate
            for held, needed, rate in zip(hand, cost, rates)
        )
        best = max(best, 1.0 - max(missing - trades, 0) / sum(cost))
    return best


def colonist_1v1_leaf_value(
    game: "Game",
    color: Color,
    *,
    is_end_of_turn: bool = True,
    cached_p7: float | None = None,
    weights: dict[str, object] | None = None,
) -> float:
    """Calibrated Colonist 1v1 position value (~10 points = 1 VP).

    Strictly invariant to opponent's hidden resource composition, opponent's
    hidden dev card types, opponent's hidden VP cards, and dev-deck ordering.
    """
    winner = game.winning_color()
    if winner is not None:
        return TERMINAL_WIN_SCORE if winner == color else -TERMINAL_WIN_SCORE

    state = game.state
    my_vps = get_actual_victory_points(state, color)
    if my_vps >= game.vps_to_win:
        return TERMINAL_WIN_SCORE

    w = weights or LEAF_WEIGHT_PRESETS["default"]
    res_weights: dict[str, float] = w["resource_weights"]  # type: ignore[assignment]
    prod_weight = float(w["prod_weight"])  # type: ignore[arg-type]
    decay_start = int(w["prod_decay_start"])  # type: ignore[arg-type]
    decay_slope = float(w["prod_decay_slope"])  # type: ignore[arg-type]
    decay_floor = float(w["prod_decay_floor"])  # type: ignore[arg-type]
    vp_slope = float(w["vp_endgame_slope"])  # type: ignore[arg-type]
    army_mult = float(w["army_mult"])  # type: ignore[arg-type]
    knight_val = float(w["knight_in_hand"])  # type: ignore[arg-type]
    port_mult = float(w["port_mult"])  # type: ignore[arg-type]

    enemies = list(get_enemy_colors(state.colors, color))
    opp_color = enemies[0] if enemies else None
    opp_vps = get_visible_victory_points(state, opp_color) if opp_color else 0

    max_vps = max(my_vps, opp_vps)
    vp_weight = 10.0 + vp_slope * max(0, max_vps - 10)
    prod_scale = max(decay_floor, 1.0 - max(0, max_vps - decay_start) * decay_slope)

    score = vp_weight * (my_vps - opp_vps)

    # 1. Effective resource production & variety (public board + robber).
    my_prod = _effective_production_by_resource(game, color, consider_robber=True)
    my_weighted_prod = sum(my_prod[r] * res_weights[r] for r in RESOURCES)
    my_variety = sum(1 for r in RESOURCES if my_prod[r] > 0)

    if opp_color is not None:
        opp_prod = _effective_production_by_resource(
            game, opp_color, consider_robber=True
        )
        opp_weighted_prod = sum(opp_prod[r] * res_weights[r] for r in RESOURCES)
        opp_variety = sum(1 for r in RESOURCES if opp_prod[r] > 0)
    else:
        opp_prod = {r: 0.0 for r in RESOURCES}
        opp_weighted_prod = 0.0
        opp_variety = 0

    score += prod_weight * prod_scale * (my_weighted_prod - opp_weighted_prod)
    score += 2.2 * prod_scale * (my_variety - opp_variety)

    my_buildings = state.buildings_by_color[color]
    owned_nodes = my_buildings[SETTLEMENT] + my_buildings[CITY]
    owned_tiles = set()
    for node_id in owned_nodes:
        owned_tiles.update(state.board.map.adjacent_tiles[node_id])
    score += 0.18 * prod_scale * len(owned_tiles)

    # 2. Port synergy (critical in 15-VP no-trading 1v1).
    my_ports = state.board.get_player_port_resources(color)
    my_port_val = _port_synergy_value(my_ports, my_prod)
    opp_ports = (
        state.board.get_player_port_resources(opp_color) if opp_color else set()
    )
    opp_port_val = _port_synergy_value(opp_ports, opp_prod) if opp_color else 0.0
    score += port_mult * prod_scale * (my_port_val - opp_port_val)

    # 3. Expansion & reachability (only valued while settlements remain).
    my_key = player_key(state, color)
    my_setts_left = state.player_state[f"{my_key}_SETTLEMENTS_AVAILABLE"]
    my_best_0, my_best_1, my_num_0 = _expansion_metrics(
        game, color, my_prod, my_ports
    )
    my_expansion = (
        6.5 * my_best_0 + 3.5 * my_best_1 + 1.2 * min(my_num_0, my_setts_left, 3)
    )
    if opp_color is not None:
        opp_key = player_key(state, opp_color)
        opp_setts_left = state.player_state[f"{opp_key}_SETTLEMENTS_AVAILABLE"]
        opp_best_0, opp_best_1, opp_num_0 = _expansion_metrics(
            game, opp_color, opp_prod, opp_ports
        )
        opp_expansion = (
            6.5 * opp_best_0 + 3.5 * opp_best_1 + 1.2 * min(opp_num_0, opp_setts_left, 3)
        )
    else:
        opp_key = None
        opp_expansion = 0.0
    score += prod_scale * (my_expansion - 0.55 * opp_expansion)

    # 4. Longest Road & Largest Army race (essential to reach 15 VP!).
    my_has_road = bool(state.player_state[f"{my_key}_HAS_ROAD"])
    my_road_len = get_longest_road_length(state, color)
    my_roads_left = state.player_state[f"{my_key}_ROADS_AVAILABLE"]
    opp_has_road = (
        bool(state.player_state[f"{opp_key}_HAS_ROAD"]) if opp_key else False
    )
    opp_road_len = get_longest_road_length(state, opp_color) if opp_color else 0

    if not my_has_road:
        road_target = max(5, opp_road_len + 1)
        roads_needed = road_target - my_road_len
        if 0 < roads_needed <= my_roads_left:
            swing_mult = 1.6 if opp_has_road else 1.0
            if roads_needed == 1:
                score += 2.6 * swing_mult
            elif roads_needed == 2:
                score += 1.0 * swing_mult
            else:
                score += 0.25 * my_road_len
    else:
        score += 0.45 * min(max(my_road_len - opp_road_len, 0), 3)

    my_has_army = bool(state.player_state[f"{my_key}_HAS_ARMY"])
    my_played_knights = get_played_dev_cards(state, color, "KNIGHT")
    opp_has_army = (
        bool(state.player_state[f"{opp_key}_HAS_ARMY"]) if opp_key else False
    )
    opp_played_knights = (
        get_played_dev_cards(state, opp_color, "KNIGHT") if opp_color else 0
    )
    if not my_has_army:
        army_target = max(3, opp_played_knights + 1)
        knights_needed = army_target - my_played_knights
        swing_mult = 1.6 if opp_has_army else 1.0
        if knights_needed == 1:
            score += 3.0 * army_mult * swing_mult
        elif knights_needed == 2:
            score += 1.2 * army_mult * swing_mult
        else:
            score += 0.35 * army_mult * my_played_knights
    else:
        score += 0.55 * army_mult * min(max(my_played_knights - opp_played_knights, 0), 3)

    # 5. Own private dev cards (VP cards already counted in my_vps) & opponent public dev count.
    my_knights_in_hand = get_dev_cards_in_hand(state, color, "KNIGHT")
    my_yop_in_hand = get_dev_cards_in_hand(state, color, "YEAR_OF_PLENTY")
    my_mono_in_hand = get_dev_cards_in_hand(state, color, "MONOPOLY")
    my_rb_in_hand = get_dev_cards_in_hand(state, color, "ROAD_BUILDING")
    score += knight_val * my_knights_in_hand
    score += 2.9 * my_yop_in_hand
    score += 2.8 * my_mono_in_hand
    if my_roads_left >= 2:
        score += 2.4 * my_rb_in_hand
    elif my_roads_left == 1:
        score += 1.2 * my_rb_in_hand

    if opp_color is not None:
        opp_devs = player_num_dev_cards(state, opp_color)
        score -= 2.1 * opp_devs

    # 6. Own hand value, port-aware build readiness, and Colonist 1v1 (>9) discard risk.
    num_own_cards = player_num_resource_cards(state, color)
    discard_limit = int(getattr(state, "discard_limit", 7))
    safe_cards = min(num_own_cards, discard_limit)
    excess_cards = max(0, num_own_cards - discard_limit)
    score += 0.60 * safe_cards + 0.15 * excess_cards
    score += 2.0 * _own_hand_readiness(game, color)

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
        cards_lost_on_seven = num_own_cards // 2
        score -= 1.65 * cards_lost_on_seven * (p7 / (1.0 / 6.0))

    if opp_color is not None:
        opp_cards = player_num_resource_cards(state, opp_color)
        score -= 0.45 * min(opp_cards, discard_limit)

    return float(score)


def _opening_completion_value(
    game: "Game", color: Color, *, weights: dict[str, object] | None = None
) -> float:
    """Evaluate a completed 1v1 initial setup (4 settlements + 4 roads)."""
    score = colonist_1v1_leaf_value(
        game, color, is_end_of_turn=False, weights=weights
    )
    state = game.state
    enemies = list(get_enemy_colors(state.colors, color))
    opp_color = enemies[0] if enemies else None

    def _setup_synergy(player_color: Color) -> float:
        prod = _effective_production_by_resource(game, player_color, consider_robber=True)
        ports = state.board.get_player_port_resources(player_color)
        synergy = 0.0
        # Penalize missing critical resources in 15-VP no-trading 1v1 (mitigated by 3:1 port).
        port_relief = 0.65 if None in ports else 1.0
        if prod["WHEAT"] <= 0.0:
            synergy -= 3.2 * port_relief
        if prod["ORE"] <= 0.0:
            synergy -= 2.4 * port_relief
        if prod["WOOD"] <= 0.0 or prod["BRICK"] <= 0.0:
            synergy -= 0.9 * port_relief
        # Number diversity across starting settlements reduces roll droughts.
        numbers = set()
        for node_id in get_player_buildings(state, player_color, SETTLEMENT):
            for tile in state.board.map.adjacent_tiles[node_id]:
                if tile.number is not None:
                    numbers.add(tile.number)
        synergy += 0.35 * len(numbers)
        return synergy

    score += _setup_synergy(color)
    if opp_color is not None:
        score -= _setup_synergy(opp_color)
    return score


def _static_setup_candidate_score(
    game: "Game",
    acting_color: Color,
    node_id: int,
    *,
    existing_prod: dict[str, float] | None = None,
    existing_ports: set | None = None,
    is_second_house: bool | None = None,
    weights: dict[str, object] | None = None,
) -> float:
    """Fast heuristic ordering for initial settlement candidates in minimax."""
    if existing_prod is None:
        existing_prod = _effective_production_by_resource(
            game, acting_color, consider_robber=True
        )
    if existing_ports is None:
        existing_ports = game.state.board.get_player_port_resources(acting_color)
    if is_second_house is None:
        is_second_house = (
            len(get_player_buildings(game.state, acting_color, SETTLEMENT)) == 1
        )
    res_weights: dict[str, float] = (
        weights["resource_weights"]  # type: ignore[index]
        if weights is not None and "resource_weights" in weights
        else RESOURCE_PRODUCTION_WEIGHTS
    )
    catan_map = game.state.board.map
    node_prod = catan_map.node_production[node_id]

    score = 0.0
    for resource, prob in node_prod.items():
        if prob <= 0:
            continue
        weight = res_weights[resource]
        scarcity = 1.45 if existing_prod[resource] == 0.0 else 1.0
        score += prob * weight * scarcity
        if is_second_house:
            # 2nd settlement yields 1 starting card per adjacent tile.
            score += 0.015 * weight

    port_lookup = _node_to_port_resource(catan_map)
    if node_id in port_lookup:
        port_res = port_lookup[node_id]
        if port_res not in existing_ports:
            if port_res is None:
                score += 0.09
            else:
                combined_res_prod = existing_prod[port_res] + node_prod.get(port_res, 0.0)
                score += 0.04 + 0.55 * combined_res_prod
    return score


def _select_opening_candidates(
    game: "Game",
    acting_color: Color,
    actions: list["Action"],
    k_limit: int,
    *,
    port_slots: int = 0,
    weights: dict[str, object] | None = None,
) -> list["Action"]:
    """Rank initial settlement actions and optionally preserve top port combos."""
    existing_prod = _effective_production_by_resource(
        game, acting_color, consider_robber=True
    )
    existing_ports = game.state.board.get_player_port_resources(acting_color)
    is_second_house = (
        len(get_player_buildings(game.state, acting_color, SETTLEMENT)) == 1
    )
    scored = [
        (
            _static_setup_candidate_score(
                game,
                acting_color,
                a.value,
                existing_prod=existing_prod,
                existing_ports=existing_ports,
                is_second_house=is_second_house,
                weights=weights,
            ),
            a,
        )
        for a in actions
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    selected = [a for _, a in scored[:k_limit]]
    if port_slots <= 0 or len(selected) >= len(actions):
        return selected

    catan_map = game.state.board.map
    port_lookup = _node_to_port_resource(catan_map)
    selected_nodes = {a.value for a in selected}

    # On pick 1 (or Seat 1's first pick), estimate best still-available tile for each
    # resource so 2:1 port combos aren't pruned before minimax can pair them.
    best_avail_res: dict[str, float] = {r: 0.0 for r in RESOURCES}
    if not is_second_house:
        for a in actions:
            np_map = catan_map.node_production[a.value]
            for r, prob in np_map.items():
                if prob > best_avail_res[r]:
                    best_avail_res[r] = prob

    port_extras: list[tuple[float, "Action"]] = []
    for base_score, a in scored[k_limit:]:
        node_id = a.value
        if node_id in selected_nodes or node_id not in port_lookup:
            continue
        port_res = port_lookup[node_id]
        if port_res in existing_ports:
            continue
        if port_res is None:
            combo_score = base_score + 0.14
        else:
            node_p = catan_map.node_production[node_id].get(port_res, 0.0)
            future_p = 0.55 * best_avail_res[port_res] if not is_second_house else 0.0
            combo_score = base_score + 0.05 + 0.65 * (
                existing_prod[port_res] + node_p + future_p
            )
        port_extras.append((combo_score, a))

    port_extras.sort(key=lambda item: item[0], reverse=True)
    selected.extend(a for _, a in port_extras[:port_slots])
    return selected


def _prune_redundant_deterministic_actions(
    game: "Game",
    color: Color,
    actions: list["Action"],
    sold_resources: frozenset[str],
) -> list["Action"]:
    """Drop strictly dominated maritime trades without losing optimal sequences."""
    ports = game.state.board.get_player_port_resources(color)
    has_3_to_1 = None in ports
    kept: list["Action"] = []
    for action in actions:
        if action.action_type not in PLANNER_DETERMINISTIC_ACTIONS:
            continue
        if action.action_type == ActionType.END_TURN:
            continue
        if action.action_type == ActionType.MARITIME_TRADE:
            give_res = action.value[0]
            take_res = action.value[4]
            if take_res in sold_resources:
                continue
            rate = sum(1 for item in action.value[:4] if item is not None)
            best_rate = 2 if give_res in ports else (3 if has_3_to_1 else 4)
            if rate > best_rate:
                continue
        kept.append(action)
    return kept


def _turn_transposition_key(game: "Game", color: Color) -> tuple:
    """Fast hashable key for same-turn deterministic state deduplication."""
    state = game.state
    board = state.board
    key = player_key(state, color)
    own_hand = tuple(get_player_freqdeck(state, color))
    own_devs = tuple(
        get_dev_cards_in_hand(state, color, card) for card in DEVELOPMENT_CARDS
    )
    return (
        own_hand,
        own_devs,
        state.player_state[f"{key}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"],
        state.free_roads_available,
        frozenset(board.buildings.items()),
        frozenset(board.roads.items()),
    )


def _score_public_robber_move(
    game: "Game",
    color: Color,
    action: "Action",
    *,
    opp_belief: OpponentHandBelief | None = None,
    opp_roll_probs: dict[int, float] | None = None,
    weights: dict[str, object] | None = None,
) -> float:
    """Score MOVE_ROBBER without peeking at opponent's hidden resource mix."""
    coordinate, robbed_color = action.value
    game_copy = game.copy()
    game_copy.state.board.robber_coordinate = coordinate
    score = colonist_1v1_leaf_value(
        game_copy, color, is_end_of_turn=False, weights=weights
    )

    # Conditional balanced-dice blocking bonus: prefer blocking tiles whose numbers
    # have higher *current* conditional probability in DiceControllerBalanced.
    if opp_roll_probs is not None:
        tile = game.state.board.map.land_tiles.get(coordinate)
        if tile is not None and tile.resource is not None and tile.number is not None:
            cond_p = opp_roll_probs.get(tile.number, number_probability(tile.number))
            static_p = number_probability(tile.number)
            delta_p = cond_p - static_p
            if delta_p != 0.0:
                weight = RESOURCE_PRODUCTION_WEIGHTS[tile.resource]
                tile_nodes = set(tile.nodes.values())
                enemies = list(get_enemy_colors(game.state.colors, color))
                opp_color = enemies[0] if enemies else None
                opp_mult = 0.0
                if opp_color is not None:
                    for n in get_player_buildings(game.state, opp_color, SETTLEMENT):
                        if n in tile_nodes:
                            opp_mult += 1.0
                    for n in get_player_buildings(game.state, opp_color, CITY):
                        if n in tile_nodes:
                            opp_mult += 2.0
                my_mult = 0.0
                for n in get_player_buildings(game.state, color, SETTLEMENT):
                    if n in tile_nodes:
                        my_mult += 1.0
                for n in get_player_buildings(game.state, color, CITY):
                    if n in tile_nodes:
                        my_mult += 2.0
                score += 14.0 * delta_p * weight * (opp_mult - my_mult)

    if (
        robbed_color is not None
        and player_num_resource_cards(game.state, robbed_color) > 0
    ):
        steal_bonus = 1.25
        if opp_belief is not None and opp_belief.total_cards > 0:
            # Expected marginal value of stealing from the opponent's public belief
            # distribution (preferring steals when opponent holds resources we need).
            base_readiness = _own_hand_readiness(game_copy, color)
            my_key = player_key(game_copy.state, color)
            expected_gain = 0.0
            for resource in RESOURCES:
                prob = opp_belief.expected[resource] / opp_belief.total_cards
                if prob <= 0.0:
                    continue
                game_copy.state.player_state[f"{my_key}_{resource}_IN_HAND"] += 1
                delta = _own_hand_readiness(game_copy, color) - base_readiness
                game_copy.state.player_state[f"{my_key}_{resource}_IN_HAND"] -= 1
                expected_gain += prob * delta
            steal_bonus += 1.6 * expected_gain
        score += steal_bonus
    return score


def _score_public_buy_dev_card(
    game: "Game",
    color: Color,
    action: "Action",
    *,
    cached_p7: float | None = None,
    leaf_fn=None,
) -> float:
    """Public-belief expected end-of-turn value of BUY_DEVELOPMENT_CARD."""
    distribution = public_unseen_development_distribution(game, color)
    if not distribution:
        return -TERMINAL_WIN_SCORE

    eval_leaf = leaf_fn or colonist_1v1_leaf_value
    base_copy = game.copy()
    ps = base_copy.state.player_state
    my_key = player_key(base_copy.state, color)
    ps[f"{my_key}_WHEAT_IN_HAND"] -= 1
    ps[f"{my_key}_SHEEP_IN_HAND"] -= 1
    ps[f"{my_key}_ORE_IN_HAND"] -= 1

    expected = 0.0
    vps_to_win = base_copy.vps_to_win
    vp_key = f"{my_key}_ACTUAL_VICTORY_POINTS"
    for card, probability in distribution:
        card_key = f"{my_key}_{card}_IN_HAND"
        ps[card_key] += 1
        if card == VICTORY_POINT:
            ps[vp_key] += 1
        if ps[vp_key] >= vps_to_win:
            val = CHANCE_WIN_UTILITY
        else:
            val = eval_leaf(
                base_copy, color, is_end_of_turn=True, cached_p7=cached_p7
            )
        ps[card_key] -= 1
        if card == VICTORY_POINT:
            ps[vp_key] -= 1
        expected += float(probability) * val
    return expected


def _score_public_monopoly(
    game: "Game",
    color: Color,
    action: "Action",
    baseline_end_turn: float,
    *,
    opp_belief: OpponentHandBelief | None = None,
    cached_p7: float | None = None,
    weights: dict[str, object] | None = None,
) -> float:
    """Public-only expected value of PLAY_MONOPOLY(resource).

    Uses either the Colonist-faithful public card counter (``opp_belief``) or
    production-share prior — strictly invariant to opponent's hidden hand state.
    """
    resource = action.value
    enemies = list(get_enemy_colors(game.state.colors, color))
    if not enemies:
        return baseline_end_turn - 10.0
    opp_color = enemies[0]
    opp_cards = player_num_resource_cards(game.state, opp_color)
    if opp_cards <= 0:
        return baseline_end_turn - 10.0

    if opp_belief is not None:
        expected_stolen = opp_belief.expected[resource]
        confidence = 1.0 if opp_belief.is_exact else 0.85
    else:
        opp_prod = _effective_production_by_resource(
            game, opp_color, consider_robber=False
        )
        total_opp_prod = sum(opp_prod.values())
        share = (opp_prod[resource] + 0.02) / (total_opp_prod + 0.10)
        expected_stolen = opp_cards * share
        confidence = 0.75

    my_vps = get_actual_victory_points(game.state, color)
    min_threshold = 1.5 if my_vps >= 11 else (1.9 if confidence >= 0.95 else 2.2)
    if expected_stolen < min_threshold:
        return baseline_end_turn - 5.0

    # Simulate gaining the expected cards on a public-only copy (NEVER touching
    # opponent's hidden hand!) to capture immediate build combos unlocked by Monopoly.
    gained = int(round(expected_stolen))
    if gained <= 0:
        return baseline_end_turn - 5.0

    sim = game.copy()
    my_key = player_key(sim.state, color)
    sim.state.player_state[f"{my_key}_MONOPOLY_IN_HAND"] -= 1
    sim.state.player_state[f"{my_key}_PLAYED_MONOPOLY"] += 1
    sim.state.player_state[f"{my_key}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"] = True
    sim.state.player_state[f"{my_key}_{resource}_IN_HAND"] += gained

    from catanatron.models.actions import generate_playable_actions

    sim.state.playable_actions = generate_playable_actions(sim.state)
    sim.playable_actions = sim.state.playable_actions

    # Evaluate stopping immediately vs taking up to 2 follow-up deterministic actions.
    best_sim_val = colonist_1v1_leaf_value(
        sim, color, is_end_of_turn=True, cached_p7=cached_p7, weights=weights
    )
    for follow in _prune_redundant_deterministic_actions(
        sim, color, list(sim.playable_actions), frozenset()
    )[:12]:
        after1 = sim.copy()
        after1.execute(follow, validate_action=False)
        if after1.winning_color() == color or (
            get_actual_victory_points(after1.state, color) >= after1.vps_to_win
        ):
            # If belief is exact, this Monopoly unlocks a guaranteed immediate win!
            if opp_belief is not None and opp_belief.is_exact:
                return TERMINAL_WIN_SCORE
            best_sim_val = max(best_sim_val, CHANCE_WIN_UTILITY)
            continue
        v1 = colonist_1v1_leaf_value(
            after1, color, is_end_of_turn=True, cached_p7=cached_p7, weights=weights
        )
        if v1 > best_sim_val:
            best_sim_val = v1
        # Check a 2nd follow-up step (e.g., trade -> build or build + build).
        for follow2 in _prune_redundant_deterministic_actions(
            after1, color, list(after1.playable_actions), frozenset()
        )[:6]:
            after2 = after1.copy()
            after2.execute(follow2, validate_action=False)
            if after2.winning_color() == color or (
                get_actual_victory_points(after2.state, color) >= after2.vps_to_win
            ):
                if opp_belief is not None and opp_belief.is_exact:
                    return TERMINAL_WIN_SCORE
                best_sim_val = max(best_sim_val, CHANCE_WIN_UTILITY)
                continue
            v2 = colonist_1v1_leaf_value(
                after2, color, is_end_of_turn=True, cached_p7=cached_p7, weights=weights
            )
            if v2 > best_sim_val:
                best_sim_val = v2

    # Credit depriving opponent of ``expected_stolen`` cards (we didn't mutate
    # opponent's hidden hand in ``sim``), scaled by belief confidence.
    opp_deprivation_bonus = 0.85 * expected_stolen * confidence
    return best_sim_val + opp_deprivation_bonus


def _score_public_knight_before_or_during_turn(
    game: "Game",
    color: Color,
    *,
    is_pre_roll: bool,
    opp_belief: OpponentHandBelief | None = None,
    weights: dict[str, object] | None = None,
) -> float:
    """Public-only value of playing a Knight now (best public robber tile + Army)."""
    from catanatron.models.actions import robber_possibilities

    knight_game = game.copy()
    my_key = player_key(knight_game.state, color)
    knight_game.state.player_state[f"{my_key}_KNIGHT_IN_HAND"] -= 1
    knight_game.state.player_state[f"{my_key}_PLAYED_KNIGHT"] += 1
    knight_game.state.player_state[f"{my_key}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"] = True

    prev_army_color, prev_army_size = get_largest_army(knight_game.state)
    maintain_largest_army(knight_game.state, color, prev_army_color, prev_army_size)
    if get_actual_victory_points(knight_game.state, color) >= knight_game.vps_to_win:
        return TERMINAL_WIN_SCORE

    robber_actions = robber_possibilities(knight_game.state, color)
    if not robber_actions:
        return colonist_1v1_leaf_value(
            knight_game, color, is_end_of_turn=not is_pre_roll, weights=weights
        )

    best_score = max(
        _score_public_robber_move(
            knight_game, color, robber_action, opp_belief=opp_belief, weights=weights
        )
        for robber_action in robber_actions
    )
    if is_pre_roll:
        catan_map = game.state.board.map
        robber_tile = catan_map.tiles[game.state.board.robber_coordinate]
        blocked_own_prod = 0.0
        for node_id in get_player_buildings(game.state, color, SETTLEMENT):
            if robber_tile in catan_map.adjacent_tiles[node_id] and robber_tile.resource:
                blocked_own_prod += get_node_production(
                    catan_map, node_id, robber_tile.resource, None
                )
        for node_id in get_player_buildings(game.state, color, CITY):
            if robber_tile in catan_map.adjacent_tiles[node_id] and robber_tile.resource:
                blocked_own_prod += 2.0 * get_node_production(
                    catan_map, node_id, robber_tile.resource, None
                )
        if blocked_own_prod <= 0.0:
            if not (
                knight_game.state.player_state[f"{my_key}_HAS_ARMY"]
                and prev_army_color != color
            ):
                best_score -= 1.2
        else:
            best_score += 8.0 * blocked_own_prod
    return best_score


@functools.lru_cache(maxsize=8)
def _load_ppo_critic(model_path: str):
    """Load and cache an SB3 MaskablePPO value head on CPU for residual leaf scoring."""
    import torch
    from sb3_contrib import MaskablePPO  # type: ignore[import-untyped]

    from catanatron.features import create_sample, get_feature_ordering
    from catanatron.gym.model_schema import (
        checkpoint_schema_path,
        read_model_schema,
    )
    from catanatron.players.learned import _preserve_inference_loader_rng

    resolved = str(Path(model_path).expanduser().resolve())
    with _preserve_inference_loader_rng():
        model = MaskablePPO.load(resolved, device="cpu")
    stored_schema = getattr(model, "catanatron_model_schema", None)
    if stored_schema is None:
        stored_schema = read_model_schema(checkpoint_schema_path(resolved))
    stored_obs = (stored_schema or {}).get("observation", {})
    feature_profile = str(stored_obs.get("feature_profile", "public_derived"))
    human_visible_obs = bool(stored_obs.get("human_visible_obs", False))
    feature_names = tuple(
        get_feature_ordering(2, "BASE", feature_profile=feature_profile)
    )
    expected_dim = int(model.observation_space.shape[0])
    if len(feature_names) != expected_dim:
        for fallback_profile in ("raw", "public_derived"):
            cand = tuple(
                get_feature_ordering(2, "BASE", feature_profile=fallback_profile)
            )
            if len(cand) == expected_dim:
                feature_profile = fallback_profile
                feature_names = cand
                break
        else:
            raise ValueError(
                f"PPO critic {model_path!r} expects obs dim {expected_dim}, "
                f"got {len(feature_names)} for profile {feature_profile!r}"
            )
    policy = model.policy
    policy.eval()

    def _eval_ppo_value(game: "Game", color: Color) -> float:
        sample = create_sample(game, color, feature_profile=feature_profile)
        if human_visible_obs and "P0_ACTUAL_VPS" in sample:
            sample["P0_ACTUAL_VPS"] = get_visible_victory_points(game.state, color)
        obs = np.fromiter(
            (sample[k] for k in feature_names),
            dtype=np.float32,
            count=len(feature_names),
        )
        with torch.inference_mode():
            obs_t = torch.from_numpy(obs).unsqueeze(0)
            return float(policy.predict_values(obs_t).item())

    return _eval_ppo_value


class ColonistPlannerPlayer(Player):
    """Hidden-info-safe Colonist 1v1 opening minimax + same-turn beam planner."""

    def __init__(
        self,
        color: Color,
        beam_width: int = 10,
        max_depth: int = 4,
        opening_search: bool = True,
        use_card_counter: bool = True,
        opponent_lookahead: bool = False,
        leaf_model_path: str | None = None,
        leaf_blend: float = 1.0,
        port_aware_opening: bool = False,
    ) -> None:
        super().__init__(color)
        self.beam_width = max(1, int(beam_width))
        self.max_depth = max(1, int(max_depth))
        self.opening_search = _as_bool(opening_search)
        self.use_card_counter = _as_bool(use_card_counter)
        self.opponent_lookahead = _as_bool(opponent_lookahead)
        self.port_aware_opening = _as_bool(port_aware_opening)
        self.leaf_model_path = (
            str(leaf_model_path)
            if leaf_model_path not in (None, "", "None", "none")
            else None
        )
        self.leaf_blend = float(leaf_blend)
        self._leaf_weights = LEAF_WEIGHT_PRESETS["default"]
        self._learned_leaf_fn = None
        self._ppo_critic_fn = None
        self._opening_value_model = None
        if self.leaf_model_path in LEAF_WEIGHT_PRESETS:
            self._leaf_weights = LEAF_WEIGHT_PRESETS[self.leaf_model_path]
        elif self.leaf_model_path is not None and self.leaf_model_path.lower().endswith(
            ".zip"
        ):
            self._ppo_critic_fn = _load_ppo_critic(self.leaf_model_path)
        elif self.leaf_model_path is not None:
            raw_payload = json.loads(Path(self.leaf_model_path).read_text(encoding="utf-8"))
            if raw_payload.get("kind") == "causal_weights":
                merged = dict(LEAF_WEIGHT_PRESETS["default"])
                merged.update(raw_payload["weights"])
                self._leaf_weights = merged
            elif raw_payload.get("kind") == "opening_value":
                from catanatron.players.opening_value import (
                    AntisymmetricOpeningValueModel,
                )

                self._opening_value_model = AntisymmetricOpeningValueModel.load(
                    self.leaf_model_path
                )
            else:
                from catanatron.players.planner_value import LearnedPlannerValueModel

                self._learned_leaf_fn = LearnedPlannerValueModel.load(
                    self.leaf_model_path
                ).make_leaf_fn()
        self.decision_stats = {
            "decisions": 0,
            "choice_decisions": 0,
            "beam_decisions": 0,
            "opening_minimax_decisions": 0,
            "opponent_lookahead_decisions": 0,
            "immediate_wins_found": 0,
            "latencies_ms": [],
        }

    def _eval_leaf(
        self,
        game: "Game",
        color: Color,
        *,
        is_end_of_turn: bool = True,
        cached_p7: float | None = None,
    ) -> float:
        if self._learned_leaf_fn is None:
            base = colonist_1v1_leaf_value(
                game,
                color,
                is_end_of_turn=is_end_of_turn,
                cached_p7=cached_p7,
                weights=self._leaf_weights,
            )
            if (
                self._ppo_critic_fn is not None
                and is_end_of_turn
                and abs(base) < TERMINAL_WIN_SCORE
                and self.leaf_blend != 0.0
            ):
                return base + self.leaf_blend * self._ppo_critic_fn(game, color)
            return base
        learned = self._learned_leaf_fn(
            game, color, is_end_of_turn=is_end_of_turn, cached_p7=cached_p7
        )
        if abs(learned) >= TERMINAL_WIN_SCORE or self.leaf_blend >= 1.0:
            return learned
        heuristic = colonist_1v1_leaf_value(
            game,
            color,
            is_end_of_turn=is_end_of_turn,
            cached_p7=cached_p7,
            weights=self._leaf_weights,
        )
        return self.leaf_blend * learned + (1.0 - self.leaf_blend) * heuristic

    def _best_initial_road_after_settlement(
        self, after_sett: "Game", acting_color: Color
    ) -> "Game":
        """Pick the highest-expansion initial road edge for ``acting_color`` in O(1)."""
        road_actions = list(after_sett.playable_actions)
        if not road_actions:
            return after_sett
        if len(road_actions) == 1:
            return self._exec_copy(after_sett, road_actions[0])

        board = after_sett.state.board
        board_buildable = board.board_buildable_ids
        existing_prod = _effective_production_by_resource(
            after_sett, acting_color, consider_robber=True
        )
        existing_ports = board.get_player_port_resources(acting_color)
        owned_setts = set(get_player_buildings(after_sett.state, acting_color, SETTLEMENT))

        def _road_expansion_score(road_action: "Action") -> float:
            u, v = road_action.value
            far_node = v if u in owned_setts else u
            # Best buildable node adjacent to the far end of this road (1 road away).
            best_next = 0.0
            open_count = 0
            for nxt in _NODE_NEIGHBORS[far_node]:
                if nxt in board_buildable:
                    open_count += 1
                    q = _node_quality(after_sett, nxt, existing_prod, existing_ports)
                    if q > best_next:
                        best_next = q
            return best_next + 0.02 * open_count

        best_road = max(road_actions, key=_road_expansion_score)
        return self._exec_copy(after_sett, best_road)

    def _opening_minimax(
        self, game: "Game", alpha: float, beta: float
    ) -> float:
        """Exact snake-draft alpha-beta minimax over remaining initial placements."""
        if not game.state.is_initial_build_phase or game.winning_color() is not None:
            if self._learned_leaf_fn is not None:
                return self._eval_leaf(game, self.color, is_end_of_turn=False)
            if self._opening_value_model is not None:
                learned_open = self._opening_value_model.evaluate(game, self.color)
                if self.leaf_blend >= 1.0:
                    return learned_open
                base_open = _opening_completion_value(
                    game, self.color, weights=self._leaf_weights
                )
                return self.leaf_blend * learned_open + (1.0 - self.leaf_blend) * base_open
            val = _opening_completion_value(
                game, self.color, weights=self._leaf_weights
            )
            if (
                self._ppo_critic_fn is not None
                and abs(val) < TERMINAL_WIN_SCORE
                and self.leaf_blend != 0.0
            ):
                val += self.leaf_blend * self._ppo_critic_fn(game, self.color)
            return val

        acting_color = game.state.current_color()
        maximizing = acting_color == self.color
        actions = list(game.playable_actions)
        if not actions:
            return _opening_completion_value(game, self.color)

        total_setts = sum(
            len(get_player_buildings(game.state, c, SETTLEMENT))
            for c in game.state.colors
        )
        remaining_setts = max(1, 2 * len(game.state.colors) - total_setts)
        k_limit = {4: 6, 3: 6, 2: 7, 1: 10}.get(remaining_setts, 6)

        if game.state.current_prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
            port_slots = 3 if self.port_aware_opening else 0
            ranked = _select_opening_candidates(
                game,
                acting_color,
                actions,
                k_limit,
                port_slots=port_slots,
                weights=self._leaf_weights,
            )
            children = []
            for sett_action in ranked:
                after_sett = game.copy()
                after_sett.execute(sett_action, validate_action=False)
                after_road = self._best_initial_road_after_settlement(
                    after_sett, acting_color
                )
                children.append(after_road)
        else:
            children = [self._exec_copy(game, act) for act in actions]

        if maximizing:
            value = float("-inf")
            for child in children:
                child_val = self._opening_minimax(child, alpha, beta)
                if child_val > value:
                    value = child_val
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    break
            return value
        else:
            value = float("inf")
            for child in children:
                child_val = self._opening_minimax(child, alpha, beta)
                if child_val < value:
                    value = child_val
                if value < beta:
                    beta = value
                if beta <= alpha:
                    break
            return value

    def _decide_initial_settlement(
        self, game: "Game", playable_actions: list["Action"]
    ) -> "Action":
        if self.opening_search:
            self.decision_stats["opening_minimax_decisions"] += 1
            total_setts = sum(
                len(get_player_buildings(game.state, c, SETTLEMENT))
                for c in game.state.colors
            )
            remaining_setts = max(1, 2 * len(game.state.colors) - total_setts)
            k_limit = {4: 7, 3: 8, 2: 10, 1: 20}.get(remaining_setts, 8)
            port_slots = 4 if self.port_aware_opening else 0
            ranked = _select_opening_candidates(
                game,
                self.color,
                playable_actions,
                k_limit,
                port_slots=port_slots,
                weights=self._leaf_weights,
            )

            best_action = ranked[0]
            best_score = float("-inf")
            alpha = float("-inf")
            beta = float("inf")
            for sett_action in ranked:
                after_sett = game.copy()
                after_sett.execute(sett_action, validate_action=False)
                if remaining_setts >= 3:
                    after_road = self._best_initial_road_after_settlement(
                        after_sett, self.color
                    )
                    score = self._opening_minimax(after_road, alpha, beta)
                else:
                    road_actions = list(after_sett.playable_actions)
                    if not road_actions:
                        score = self._opening_minimax(after_sett, alpha, beta)
                    else:
                        score = float("-inf")
                        for road_action in road_actions:
                            after_road = self._exec_copy(after_sett, road_action)
                            val = self._opening_minimax(after_road, alpha, beta)
                            if val > score:
                                score = val
                if score > best_score:
                    best_score = score
                    best_action = sett_action
                if best_score > alpha:
                    alpha = best_score
            return best_action

        # Legacy 1-ply fallback (when opening_search=False).
        best_action = playable_actions[0]
        best_score = float("-inf")
        for action in playable_actions:
            after_sett = game.copy()
            after_sett.execute(action, validate_action=False)
            road_actions = list(after_sett.playable_actions)
            if not road_actions:
                score = colonist_1v1_leaf_value(
                    after_sett, self.color, is_end_of_turn=False
                )
            else:
                score = max(
                    colonist_1v1_leaf_value(
                        self._exec_copy(after_sett, road_action),
                        self.color,
                        is_end_of_turn=False,
                    )
                    for road_action in road_actions
                )
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    def _decide_initial_road(
        self, game: "Game", playable_actions: list["Action"]
    ) -> "Action":
        if self.opening_search:
            best_action = playable_actions[0]
            best_score = float("-inf")
            alpha = float("-inf")
            for action in playable_actions:
                child = game.copy()
                child.execute(action, validate_action=False)
                score = self._opening_minimax(child, alpha, float("inf"))
                if score > best_score:
                    best_score = score
                    best_action = action
                if best_score > alpha:
                    alpha = best_score
            return best_action
        return self._decide_simple_deterministic(
            game, playable_actions, is_end_of_turn=False
        )

    @staticmethod
    def _exec_copy(game: "Game", action: "Action") -> "Game":
        copied = game.copy()
        copied.execute(action, validate_action=False)
        return copied

    def _decide_optimal_discard(
        self, game: "Game", playable_actions: list["Action"]
    ) -> "Action":
        """Exact global multi-card discard search over the 5 resource buckets."""
        player_index = game.state.color_to_index[self.color]
        remaining = int(game.state.discard_counts[player_index])
        if remaining <= 1:
            return self._decide_simple_deterministic(
                game, playable_actions, is_end_of_turn=False
            )

        hand = get_player_freqdeck(game.state, self.color)
        legal_by_res = {action.value: action for action in playable_actions}
        # Enumerate all valid discard multisets summing to ``remaining`` (typically 10-40).
        base_copy = game.copy()
        ps = base_copy.state.player_state
        my_key = player_key(base_copy.state, self.color)
        res_keys = [f"{my_key}_{r}_IN_HAND" for r in RESOURCES]
        orig_counts = [int(hand[i]) for i in range(5)]

        best_score = float("-inf")
        best_discard: tuple[int, ...] | None = None

        def _search(idx: int, left: int, chosen: list[int]) -> None:
            nonlocal best_score, best_discard
            if idx == 4:
                if 0 <= left <= orig_counts[4]:
                    chosen[4] = left
                    for i in range(5):
                        ps[res_keys[i]] = orig_counts[i] - chosen[i]
                    val = self._eval_leaf(
                        base_copy, self.color, is_end_of_turn=False
                    )
                    if val > best_score:
                        best_score = val
                        best_discard = tuple(chosen)
                return
            # Upper/lower bounds on how many of resource idx we can discard.
            rest_cap = sum(orig_counts[idx + 1 :])
            lo = max(0, left - rest_cap)
            hi = min(orig_counts[idx], left)
            for d in range(lo, hi + 1):
                chosen[idx] = d
                _search(idx + 1, left - d, chosen)

        _search(0, remaining, [0, 0, 0, 0, 0])
        if best_discard is not None:
            for idx, r in enumerate(RESOURCES):
                if best_discard[idx] > 0 and r in legal_by_res:
                    return legal_by_res[r]
        return self._decide_simple_deterministic(
            game, playable_actions, is_end_of_turn=False
        )

    def _decide_simple_deterministic(
        self,
        game: "Game",
        playable_actions: list["Action"],
        *,
        is_end_of_turn: bool = False,
    ) -> "Action":
        best_action = playable_actions[0]
        best_score = float("-inf")
        for action in playable_actions:
            copy_game = game.copy()
            copy_game.execute(action, validate_action=False)
            score = self._eval_leaf(
                copy_game, self.color, is_end_of_turn=is_end_of_turn
            )
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    def _decide_pre_roll(
        self,
        game: "Game",
        playable_actions: list["Action"],
        *,
        opp_belief: OpponentHandBelief | None = None,
    ) -> "Action":
        roll_action = next(
            (a for a in playable_actions if a.action_type == ActionType.ROLL),
            playable_actions[0],
        )
        baseline = self._eval_leaf(game, self.color, is_end_of_turn=False)
        best_action = roll_action
        best_score = baseline

        for action in playable_actions:
            if action.action_type == ActionType.PLAY_KNIGHT_CARD:
                knight_score = _score_public_knight_before_or_during_turn(
                    game,
                    self.color,
                    is_pre_roll=True,
                    opp_belief=opp_belief,
                    weights=self._leaf_weights,
                )
                if knight_score > best_score:
                    best_score = knight_score
                    best_action = action
            elif action.action_type == ActionType.PLAY_ROAD_BUILDING:
                rb_game = game.copy()
                rb_game.execute(action, validate_action=False)
                if self._can_win_this_turn_deterministically(rb_game, max_steps=2):
                    return action
        return best_action

    def _can_win_this_turn_deterministically(
        self, game: "Game", *, max_steps: int = 2
    ) -> bool:
        if game.winning_color() == self.color or (
            get_actual_victory_points(game.state, self.color) >= game.vps_to_win
        ):
            return True
        if max_steps <= 0 or game.state.current_color() != self.color:
            return False
        for action in game.playable_actions:
            if action.action_type not in PLANNER_DETERMINISTIC_ACTIONS:
                continue
            if action.action_type == ActionType.END_TURN:
                continue
            child = game.copy()
            child.execute(action, validate_action=False)
            if self._can_win_this_turn_deterministically(
                child, max_steps=max_steps - 1
            ):
                return True
        return False

    def _decide_post_roll_beam(
        self,
        game: "Game",
        playable_actions: list["Action"],
        *,
        opp_belief: OpponentHandBelief | None = None,
    ) -> "Action":
        """Multi-ply deterministic beam planner + public-EV chance/special actions."""
        self.decision_stats["beam_decisions"] += 1

        enemies = list(get_enemy_colors(game.state.colors, self.color))
        opp_roll_probs = (
            _public_roll_probabilities(game, enemies[0])
            if enemies
            else {t: number_probability(t) for t in range(2, 13)}
        )
        cached_p7 = max(0.0, min(1.0, opp_roll_probs.get(7, 1.0 / 6.0)))

        end_turn = next(
            (a for a in playable_actions if a.action_type == ActionType.END_TURN),
            None,
        )
        best_end_by_root: dict[Action, tuple[float, "Game"]] = {}
        if end_turn is not None:
            end_copy = game.copy()
            end_copy.execute(end_turn, validate_action=False)
            best_score = self._eval_leaf(
                end_copy, self.color, is_end_of_turn=True, cached_p7=cached_p7
            )
            best_action = end_turn
            best_end_by_root[end_turn] = (best_score, end_copy)
        else:
            best_score = float("-inf")
            best_action = playable_actions[0]

        baseline_end_turn = best_score

        # 1. Score non-deterministic / special root actions via public-only evaluators.
        for action in playable_actions:
            if action.action_type == ActionType.BUY_DEVELOPMENT_CARD:
                val = _score_public_buy_dev_card(
                    game,
                    self.color,
                    action,
                    cached_p7=cached_p7,
                    leaf_fn=self._eval_leaf,
                )
                if val > best_score:
                    best_score = val
                    best_action = action
            elif action.action_type == ActionType.PLAY_KNIGHT_CARD:
                val = _score_public_knight_before_or_during_turn(
                    game,
                    self.color,
                    is_pre_roll=False,
                    opp_belief=opp_belief,
                    weights=self._leaf_weights,
                )
                if val > best_score:
                    best_score = val
                    best_action = action
                    if val >= TERMINAL_WIN_SCORE:
                        self.decision_stats["immediate_wins_found"] += 1
                        return best_action
            elif action.action_type == ActionType.PLAY_MONOPOLY:
                val = _score_public_monopoly(
                    game,
                    self.color,
                    action,
                    baseline_end_turn,
                    opp_belief=opp_belief,
                    cached_p7=cached_p7,
                    weights=self._leaf_weights,
                )
                if val > best_score:
                    best_score = val
                    best_action = action
                    if val >= TERMINAL_WIN_SCORE:
                        self.decision_stats["immediate_wins_found"] += 1
                        return best_action

        # 2. Deterministic multi-ply beam search across builds, trades, YOP, Road Building.
        visited: set[tuple] = {_turn_transposition_key(game, self.color)}
        frontier: list[tuple[float, "Game", "Action | None", frozenset[str]]] = [
            (baseline_end_turn, game, None, frozenset())
        ]

        for _depth in range(self.max_depth):
            next_candidates: list[
                tuple[float, int, "Game", "Action", frozenset[str]]
            ] = []
            tie_counter = 0
            for _rank_score, current_game, root_action, sold in frontier:
                if current_game.state.current_color() != self.color:
                    continue
                det_actions = _prune_redundant_deterministic_actions(
                    current_game,
                    self.color,
                    list(current_game.playable_actions),
                    sold,
                )
                for action in det_actions:
                    child = current_game.copy()
                    child.execute(action, validate_action=False)
                    chosen_root = action if root_action is None else root_action

                    if child.winning_color() == self.color or (
                        get_actual_victory_points(child.state, self.color)
                        >= child.vps_to_win
                    ):
                        self.decision_stats["immediate_wins_found"] += 1
                        return chosen_root

                    tkey = _turn_transposition_key(child, self.color)
                    if tkey in visited:
                        continue
                    visited.add(tkey)

                    new_sold = (
                        sold | {action.value[0]}
                        if action.action_type == ActionType.MARITIME_TRADE
                        else sold
                    )

                    if not child.state.is_road_building:
                        end_val = self._eval_leaf(
                            child, self.color, is_end_of_turn=True, cached_p7=cached_p7
                        )
                        prev = best_end_by_root.get(chosen_root)
                        if prev is None or end_val > prev[0]:
                            best_end_by_root[chosen_root] = (end_val, child)
                        if end_val > best_score:
                            best_score = end_val
                            best_action = chosen_root

                        buy_dev = next(
                            (
                                a
                                for a in child.playable_actions
                                if a.action_type == ActionType.BUY_DEVELOPMENT_CARD
                            ),
                            None,
                        )
                        if buy_dev is not None:
                            buy_val = _score_public_buy_dev_card(
                                child,
                                self.color,
                                buy_dev,
                                cached_p7=cached_p7,
                                leaf_fn=self._eval_leaf,
                            )
                            if buy_val > best_score:
                                best_score = buy_val
                                best_action = chosen_root

                    # Reuse end_val as rank_val whenever discard penalty is zero
                    # (cutting leaf evaluations in half on <=9-card turns!).
                    if (
                        not child.state.is_road_building
                        and player_num_resource_cards(child.state, self.color)
                        <= int(getattr(child.state, "discard_limit", 7))
                    ):
                        rank_val = end_val
                    else:
                        rank_val = self._eval_leaf(
                            child, self.color, is_end_of_turn=False, cached_p7=cached_p7
                        )
                    next_candidates.append(
                        (rank_val, tie_counter, child, chosen_root, new_sold)
                    )
                    tie_counter += 1

            if not next_candidates:
                break
            next_candidates.sort(key=lambda item: (-item[0], item[1]))
            frontier = [
                (score, state_game, root_act, new_sold)
                for score, _idx, state_game, root_act, new_sold in next_candidates[
                    : self.beam_width
                ]
            ]

        # 3. 1-opponent-turn belief-aware expectimax tie-breaker on close deterministic plans.
        if (
            self.opponent_lookahead
            and opp_belief is not None
            and best_action in best_end_by_root
            and len(best_end_by_root) >= 2
            and not game.state.is_road_building
        ):
            top_roots = sorted(
                best_end_by_root.items(), key=lambda item: -item[1][0]
            )
            top_static = top_roots[0][1][0]
            contenders = [
                (act, val, st)
                for act, (val, st) in top_roots[:3]
                if top_static - val <= 4.5
            ]
            if len(contenders) >= 2:
                self.decision_stats["opponent_lookahead_decisions"] += 1
                best_combined = float("-inf")
                for act, static_val, end_state in contenders:
                    opp_ev = _evaluate_opponent_turn_expectimax(
                        end_state, self.color, opp_belief, opp_roll_probs
                    )
                    combined = 0.65 * static_val + 0.35 * opp_ev
                    if combined > best_combined:
                        best_combined = combined
                        best_action = act

        return best_action

    def decide(
        self, game: "Game", playable_actions: list["Action"]
    ) -> "Action":
        self.decision_stats["decisions"] += 1
        if len(playable_actions) <= 1:
            return playable_actions[0]
        self.decision_stats["choice_decisions"] += 1
        started = time.perf_counter()

        prompt = game.state.current_prompt
        if prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
            selected = self._decide_initial_settlement(game, playable_actions)
        elif prompt == ActionPrompt.BUILD_INITIAL_ROAD:
            selected = self._decide_initial_road(game, playable_actions)
        elif prompt == ActionPrompt.DISCARD:
            selected = self._decide_optimal_discard(game, playable_actions)
        else:
            opp_belief = (
                estimate_opponent_hand_belief(game, self.color)
                if self.use_card_counter
                else None
            )
            if prompt == ActionPrompt.MOVE_ROBBER:
                enemies = list(get_enemy_colors(game.state.colors, self.color))
                opp_roll_probs = (
                    _public_roll_probabilities(game, enemies[0])
                    if (self.opponent_lookahead and enemies)
                    else None
                )
                selected = max(
                    playable_actions,
                    key=lambda action: _score_public_robber_move(
                        game,
                        self.color,
                        action,
                        opp_belief=opp_belief,
                        opp_roll_probs=opp_roll_probs,
                        weights=self._leaf_weights,
                    ),
                )
            elif any(a.action_type == ActionType.ROLL for a in playable_actions):
                selected = self._decide_pre_roll(
                    game, playable_actions, opp_belief=opp_belief
                )
            else:
                selected = self._decide_post_roll_beam(
                    game, playable_actions, opp_belief=opp_belief
                )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.decision_stats["latencies_ms"].append(elapsed_ms)
        return selected

    def stats_summary(self) -> dict[str, object]:
        latencies = np.asarray(self.decision_stats["latencies_ms"], dtype=float)
        return {
            "decisions": int(self.decision_stats["decisions"]),
            "choice_decisions": int(self.decision_stats["choice_decisions"]),
            "beam_decisions": int(self.decision_stats["beam_decisions"]),
            "opening_minimax_decisions": int(
                self.decision_stats["opening_minimax_decisions"]
            ),
            "opponent_lookahead_decisions": int(
                self.decision_stats["opponent_lookahead_decisions"]
            ),
            "immediate_wins_found": int(self.decision_stats["immediate_wins_found"]),
            "latency_mean_ms": float(latencies.mean()) if len(latencies) else None,
            "latency_p95_ms": (
                float(np.percentile(latencies, 95)) if len(latencies) else None
            ),
            "latency_max_ms": float(latencies.max()) if len(latencies) else None,
        }

    def __repr__(self) -> str:
        return (
            super().__repr__()
            + f"(beam_width={self.beam_width},max_depth={self.max_depth},"
            f"opening_search={self.opening_search},use_card_counter={self.use_card_counter},"
            f"opponent_lookahead={self.opponent_lookahead})"
        )

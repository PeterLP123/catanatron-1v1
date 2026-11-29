"""Colonist-faithful public opponent resource belief tracker (1v1).

Replays only human-visible public events from ``game.state.action_records``
without ever inspecting the opponent's hidden hand in ``game.state.player_state``
or reading which card the opponent discarded on a 7 (hidden on Colonist.io).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from catanatron.features import get_node_production
from catanatron.models.enums import CITY, RESOURCES, SETTLEMENT, ActionType
from catanatron.models.player import Color
from catanatron.state_functions import (
    get_enemy_colors,
    get_player_buildings,
    player_num_resource_cards,
)

if TYPE_CHECKING:
    from catanatron.game import Game


_ROAD_COST = {"WOOD": 1.0, "BRICK": 1.0}
_SETTLEMENT_COST = {"WOOD": 1.0, "BRICK": 1.0, "SHEEP": 1.0, "WHEAT": 1.0}
_CITY_COST = {"WHEAT": 2.0, "ORE": 3.0}
_DEV_COST = {"SHEEP": 1.0, "WHEAT": 1.0, "ORE": 1.0}


@dataclass(frozen=True)
class OpponentHandBelief:
    """Public belief over the opponent's resource cards in 1v1 play."""

    expected: dict[str, float]
    total_cards: int
    uncertain_discards: int

    @property
    def is_exact(self) -> bool:
        return self.uncertain_discards == 0


def _subtract_cost(hand: dict[str, float], cost: dict[str, float]) -> None:
    for resource, amount in cost.items():
        hand[resource] = max(0.0, hand[resource] - amount)


def _subtract_unknown_card(hand: dict[str, float]) -> None:
    total = sum(hand.values())
    if total <= 1e-9:
        return
    scale = max(0.0, (total - 1.0) / total)
    for resource in RESOURCES:
        hand[resource] *= scale


def _initial_desert_coordinate(game: "Game"):
    for coord, tile in game.state.board.map.land_tiles.items():
        if tile.resource is None:
            return coord
    return game.state.board.robber_coordinate


def _production_prior(game: "Game", opp_color: Color, total_cards: int) -> dict[str, float]:
    board = game.state.board
    catan_map = board.map
    settlements = get_player_buildings(game.state, opp_color, SETTLEMENT)
    cities = get_player_buildings(game.state, opp_color, CITY)
    weights = {}
    for resource in RESOURCES:
        prod = 0.0
        for node_id in settlements:
            prod += get_node_production(catan_map, node_id, resource, None)
        for node_id in cities:
            prod += 2.0 * get_node_production(catan_map, node_id, resource, None)
        weights[resource] = prod + 0.02
    denom = sum(weights.values())
    return {r: total_cards * (weights[r] / denom) for r in RESOURCES}


def estimate_opponent_hand_belief(
    game: "Game", viewer_color: Color
) -> OpponentHandBelief:
    """Estimate opponent's resource distribution strictly from public history.

    Guarantees:
    - Never reads ``state.player_state[f"{opp_key}_{RES}_IN_HAND"]``.
    - Never reads ``action.value`` on opponent ``DISCARD_RESOURCE`` records
      (matching Colonist.io where opponent discards are hidden).
    - Sums strictly to the public ``player_num_resource_cards(state, opp_color)``.
    """
    state = game.state
    enemies = list(get_enemy_colors(state.colors, viewer_color))
    if not enemies:
        return OpponentHandBelief(
            expected={r: 0.0 for r in RESOURCES},
            total_cards=0,
            uncertain_discards=0,
        )

    opp_color = enemies[0]
    opp_total = int(player_num_resource_cards(state, opp_color))
    if opp_total <= 0:
        return OpponentHandBelief(
            expected={r: 0.0 for r in RESOURCES},
            total_cards=0,
            uncertain_discards=0,
        )

    records = state.action_records
    if not records:
        return OpponentHandBelief(
            expected=_production_prior(game, opp_color, opp_total),
            total_cards=opp_total,
            uncertain_discards=1,
        )

    catan_map = state.board.map
    tiles_by_number: dict[int, list[tuple[object, str, tuple[int, ...]]]] = {}
    for coord, tile in catan_map.land_tiles.items():
        if tile.resource is not None and tile.number is not None:
            tiles_by_number.setdefault(tile.number, []).append(
                (coord, tile.resource, tuple(tile.nodes.values()))
            )

    robber_coord = _initial_desert_coordinate(game)
    num_players = len(state.colors)
    setup_roads = 0
    in_setup = True

    opp_buildings: dict[int, int] = {}
    my_buildings: dict[int, int] = {}
    opp_settlements_placed = 0
    my_settlements_placed = 0
    opp_free_roads = 0
    my_free_roads = 0

    opp_hand = {r: 0.0 for r in RESOURCES}
    my_hand = {r: 0.0 for r in RESOURCES}
    uncertain_discards = 0

    for record in records:
        action = record.action
        atype = action.action_type
        color = action.color
        is_opp = color == opp_color
        is_me = color == viewer_color

        if atype == ActionType.BUILD_SETTLEMENT:
            node_id = action.value
            if is_opp:
                opp_buildings[node_id] = 1
                opp_settlements_placed += 1
                if in_setup:
                    if opp_settlements_placed == 2:
                        for tile in catan_map.adjacent_tiles[node_id]:
                            if tile.resource is not None:
                                opp_hand[tile.resource] += 1.0
                else:
                    _subtract_cost(opp_hand, _SETTLEMENT_COST)
            elif is_me:
                my_buildings[node_id] = 1
                my_settlements_placed += 1
                if in_setup:
                    if my_settlements_placed == 2:
                        for tile in catan_map.adjacent_tiles[node_id]:
                            if tile.resource is not None:
                                my_hand[tile.resource] += 1.0
                else:
                    _subtract_cost(my_hand, _SETTLEMENT_COST)

        elif atype == ActionType.BUILD_CITY:
            node_id = action.value
            if is_opp:
                opp_buildings[node_id] = 2
                _subtract_cost(opp_hand, _CITY_COST)
            elif is_me:
                my_buildings[node_id] = 2
                _subtract_cost(my_hand, _CITY_COST)

        elif atype == ActionType.BUILD_ROAD:
            if in_setup:
                setup_roads += 1
                if setup_roads >= 2 * num_players:
                    in_setup = False
            elif is_opp:
                if opp_free_roads > 0:
                    opp_free_roads -= 1
                else:
                    _subtract_cost(opp_hand, _ROAD_COST)
            elif is_me:
                if my_free_roads > 0:
                    my_free_roads -= 1
                else:
                    _subtract_cost(my_hand, _ROAD_COST)

        elif atype == ActionType.PLAY_ROAD_BUILDING:
            if is_opp:
                opp_free_roads = 2
            elif is_me:
                my_free_roads = 2

        elif atype == ActionType.END_TURN:
            if is_opp:
                opp_free_roads = 0
            elif is_me:
                my_free_roads = 0

        elif atype == ActionType.BUY_DEVELOPMENT_CARD:
            if is_opp:
                _subtract_cost(opp_hand, _DEV_COST)
            elif is_me:
                _subtract_cost(my_hand, _DEV_COST)

        elif atype == ActionType.MARITIME_TRADE:
            trade_offer = action.value
            target_hand = opp_hand if is_opp else (my_hand if is_me else None)
            if target_hand is not None:
                for give_res in trade_offer[:-1]:
                    if give_res is not None:
                        target_hand[give_res] = max(0.0, target_hand[give_res] - 1.0)
                take_res = trade_offer[-1]
                if take_res is not None:
                    target_hand[take_res] += 1.0

        elif atype == ActionType.PLAY_YEAR_OF_PLENTY:
            target_hand = opp_hand if is_opp else (my_hand if is_me else None)
            if target_hand is not None:
                for res in action.value:
                    target_hand[res] += 1.0

        elif atype == ActionType.ROLL:
            if record.result is not None:
                roll_total = record.result[0] + record.result[1]
                if roll_total != 7:
                    for coord, res, nodes in tiles_by_number.get(roll_total, ()):
                        if coord == robber_coord:
                            continue
                        for node_id in nodes:
                            if node_id in opp_buildings:
                                opp_hand[res] += opp_buildings[node_id]
                            if node_id in my_buildings:
                                my_hand[res] += my_buildings[node_id]

        elif atype == ActionType.MOVE_ROBBER:
            coord, robbed_color = action.value
            robber_coord = coord
            stolen = record.result
            if stolen is not None:
                # In 1v1, both players observe the stolen card (either we drew it
                # from opponent or opponent drew it from our own hand).
                if robbed_color == opp_color and is_me:
                    opp_hand[stolen] = max(0.0, opp_hand[stolen] - 1.0)
                    my_hand[stolen] += 1.0
                elif robbed_color == viewer_color and is_opp:
                    my_hand[stolen] = max(0.0, my_hand[stolen] - 1.0)
                    opp_hand[stolen] += 1.0

        elif atype == ActionType.PLAY_MONOPOLY:
            mono_res = action.value
            if is_me:
                # We stole all of opponent's cards of mono_res.
                my_hand[mono_res] += opp_hand[mono_res]
                opp_hand[mono_res] = 0.0
            elif is_opp:
                # Opponent stole all of our cards of mono_res (known to us).
                opp_hand[mono_res] += my_hand[mono_res]
                my_hand[mono_res] = 0.0

        elif atype == ActionType.DISCARD_RESOURCE:
            if is_opp:
                # Deliberately ignore action.value: opponent discards are hidden on Colonist.io.
                _subtract_unknown_card(opp_hand)
                uncertain_discards += 1
            elif is_me:
                res = action.value
                my_hand[res] = max(0.0, my_hand[res] - 1.0)

        elif atype == ActionType.CONFIRM_TRADE:
            offering = action.value[:5]
            asking = action.value[5:10]
            partner = action.value[10]
            if is_opp and partner == viewer_color:
                for res, off_n, ask_n in zip(RESOURCES, offering, asking):
                    opp_hand[res] = max(0.0, opp_hand[res] - off_n + ask_n)
                    my_hand[res] = max(0.0, my_hand[res] + off_n - ask_n)
            elif is_me and partner == opp_color:
                for res, off_n, ask_n in zip(RESOURCES, offering, asking):
                    my_hand[res] = max(0.0, my_hand[res] - off_n + ask_n)
                    opp_hand[res] = max(0.0, opp_hand[res] + off_n - ask_n)

    # Renormalize strictly to the public opponent hand total.
    tracked_sum = sum(opp_hand.values())
    if tracked_sum <= 1e-9:
        expected = _production_prior(game, opp_color, opp_total)
        uncertain_discards = max(uncertain_discards, 1)
    else:
        scale = opp_total / tracked_sum
        expected = {r: opp_hand[r] * scale for r in RESOURCES}

    return OpponentHandBelief(
        expected=expected,
        total_cards=opp_total,
        uncertain_discards=uncertain_discards,
    )

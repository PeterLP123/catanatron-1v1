"""Public-state opening value features and pure-NumPy antisymmetric evaluator.

All features at setup completion are computed strictly from public board geometry,
public port locations, public initial road/settlement placements, and the public
2nd-settlement resource grant — never reading hidden opponent hand counters,
hidden dev cards, hidden VPs, or dev-deck order.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from catanatron.models.board import STATIC_GRAPH
from catanatron.models.enums import RESOURCES, ROAD, SETTLEMENT, ActionType
from catanatron.models.map import number_probability
from catanatron.models.player import Color
from catanatron.state_functions import get_enemy_colors, get_player_buildings

if TYPE_CHECKING:
    from catanatron.game import Game

_NODE_NEIGHBORS: dict[int, tuple[int, ...]] = {
    node_id: tuple(STATIC_GRAPH.neighbors(node_id)) for node_id in STATIC_GRAPH.nodes()
}

OPENING_PLAYER_FEATURE_NAMES: tuple[str, ...] = (
    # Raw effective production by resource (5)
    "prod_WOOD",
    "prod_BRICK",
    "prod_SHEEP",
    "prod_WHEAT",
    "prod_ORE",
    # Aggregate production & scarcity (7)
    "total_prod",
    "prod_min_5",
    "num_resources_covered",
    "missing_wheat",
    "missing_ore",
    "missing_wood_or_brick",
    "missing_sheep",
    # Archetype synergies (5)
    "ows_min",
    "ows_sum",
    "city_min",
    "road_min",
    "sett_min",
    # Port synergies (5)
    "has_3to1_port",
    "port_3to1_x_total_prod",
    "num_2to1_ports",
    "port_2to1_match_prod",
    "port_effective_wildcard",
    # Roll diversity & robber vulnerability (5)
    "unique_numbers",
    "num_6_or_8_touches",
    "max_single_tile_prod",
    "shared_high_tile_with_opp",
    "solo_high_tile_prod",
    # Road & expansion geometry (6)
    "best_1road_spot_quality",
    "second_1road_spot_quality",
    "num_1road_spots",
    "best_2road_spot_quality",
    "port_1road_match_prod",
    "contested_1road_spots",
    # Publicly inferred starting hand from 2nd settlement (5)
    "start_cards_total",
    "start_wood_brick",
    "start_ows",
    "start_ore_wheat",
    "start_matching_port",
)

NUM_OPENING_PLAYER_FEATURES = len(OPENING_PLAYER_FEATURE_NAMES)


@functools.lru_cache(maxsize=64)
def _node_to_port_resource(catan_map) -> dict[int, str | None]:
    mapping: dict[int, str | None] = {}
    for port_res, port_nodes in catan_map.port_nodes.items():
        for node_id in port_nodes:
            mapping[node_id] = port_res
    return mapping


def _public_second_settlement_hand(game: "Game", player_color: Color) -> dict[str, int]:
    """Infer a player's exact starting cards strictly from the public 2nd settlement."""
    hand = {r: 0 for r in RESOURCES}
    setts = [
        rec.action.value
        for rec in game.state.action_records
        if rec.action.action_type == ActionType.BUILD_SETTLEMENT
        and rec.action.color == player_color
    ]
    if len(setts) < 2:
        return hand
    second_node = setts[1]
    for tile in game.state.board.map.adjacent_tiles[second_node]:
        if tile.resource is not None:
            hand[tile.resource] += 1
    return hand


def _player_road_frontier(board, player_color: Color) -> set[int]:
    """Nodes currently touched by ``player_color``'s roads or settlements."""
    owned_nodes = set()
    for node_id, (c, _) in board.buildings.items():
        if c == player_color:
            owned_nodes.add(node_id)
    for edge, c in board.roads.items():
        if c == player_color:
            owned_nodes.add(edge[0])
            owned_nodes.add(edge[1])
    return owned_nodes


def _one_road_buildable_nodes(board, player_color: Color) -> set[int]:
    """Buildable intersections reachable by building at most 1 road."""
    frontier = _player_road_frontier(board, player_color)
    buildable = board.board_buildable_ids
    # Exclude opponent-occupied intermediate intersections (cannot route through them).
    opp_blocked = {
        nid for nid, (c, _) in board.buildings.items() if c != player_color
    }
    spots: set[int] = set()
    for nid in frontier:
        if nid in buildable:
            spots.add(nid)
        if nid in opp_blocked:
            continue
        for nxt in _NODE_NEIGHBORS[nid]:
            if nxt in buildable:
                spots.add(nxt)
    return spots


def _two_road_buildable_nodes(board, player_color: Color) -> set[int]:
    """Buildable intersections reachable within 2 roads."""
    frontier = _player_road_frontier(board, player_color)
    buildable = board.board_buildable_ids
    opp_blocked = {
        nid for nid, (c, _) in board.buildings.items() if c != player_color
    }
    step1: set[int] = set(frontier)
    for nid in frontier:
        if nid in opp_blocked:
            continue
        for nxt in _NODE_NEIGHBORS[nid]:
            step1.add(nxt)
    spots: set[int] = set()
    for nid in step1:
        if nid in buildable:
            spots.add(nid)
        if nid in opp_blocked:
            continue
        for nxt in _NODE_NEIGHBORS[nid]:
            if nxt in buildable:
                spots.add(nxt)
    return spots


def _expansion_node_quality(
    catan_map,
    port_lookup: dict[int, str | None],
    node_id: int,
    prod: dict[str, float],
    ports: set,
) -> float:
    node_prod = catan_map.node_production[node_id]
    q = 0.0
    for r, p in node_prod.items():
        if p <= 0.0:
            continue
        # Bonus for filling a missing resource.
        q += p * (1.45 if prod[r] <= 0.0 else 1.0)
    if node_id in port_lookup:
        pr = port_lookup[node_id]
        if pr not in ports:
            if pr is None:
                q += 0.12
            else:
                q += 0.05 + 0.55 * (prod[pr] + node_prod.get(pr, 0.0))
    return q


def extract_opening_player_features(
    game: "Game", player_color: Color, opp_color: Color | None
) -> np.ndarray:
    """Extract 38 strictly public opening features for ``player_color``."""
    state = game.state
    board = state.board
    catan_map = board.map
    robber_coord = board.robber_coordinate
    port_lookup = _node_to_port_resource(catan_map)

    my_setts = get_player_buildings(state, player_color, SETTLEMENT)
    opp_setts = (
        get_player_buildings(state, opp_color, SETTLEMENT)
        if opp_color is not None
        else []
    )

    robber_tile = catan_map.land_tiles.get(robber_coord)
    robber_tile_id = robber_tile.id if robber_tile is not None else None

    prod = {r: 0.0 for r in RESOURCES}
    numbers: set[int] = set()
    num_6_or_8 = 0.0
    tile_prod_acc: dict[int, float] = {}
    tile_meta: dict[int, tuple[int, float]] = {}

    for nid in my_setts:
        for tile in catan_map.adjacent_tiles[nid]:
            if tile.resource is None or tile.number is None:
                continue
            p = number_probability(tile.number)
            eff_p = 0.25 * p if tile.id == robber_tile_id else p
            prod[tile.resource] += eff_p
            numbers.add(tile.number)
            if tile.number in (6, 8):
                num_6_or_8 += 1.0
            tile_prod_acc[tile.id] = tile_prod_acc.get(tile.id, 0.0) + eff_p
            tile_meta[tile.id] = (tile.number, eff_p)

    opp_tile_ids: set[int] = set()
    for nid in opp_setts:
        for tile in catan_map.adjacent_tiles[nid]:
            if tile.resource is not None and tile.number is not None:
                opp_tile_ids.add(tile.id)

    max_single_tile = max(tile_prod_acc.values(), default=0.0)
    shared_high = 0.0
    solo_high = 0.0
    for tid, tot_p in tile_prod_acc.items():
        t_num, _ = tile_meta[tid]
        if tid in opp_tile_ids:
            if t_num in (6, 8, 5, 9):
                shared_high += tot_p
        else:
            if t_num in (6, 8, 5, 9):
                solo_high += tot_p

    p_wood = prod["WOOD"]
    p_brick = prod["BRICK"]
    p_sheep = prod["SHEEP"]
    p_wheat = prod["WHEAT"]
    p_ore = prod["ORE"]
    total_prod = p_wood + p_brick + p_sheep + p_wheat + p_ore
    prod_min_5 = min(p_wood, p_brick, p_sheep, p_wheat, p_ore)
    num_covered = sum(1.0 for v in prod.values() if v > 0.0) / 5.0
    missing_wheat = 1.0 if p_wheat <= 0.0 else 0.0
    missing_ore = 1.0 if p_ore <= 0.0 else 0.0
    missing_wb = 1.0 if (p_wood <= 0.0 or p_brick <= 0.0) else 0.0
    missing_sheep = 1.0 if p_sheep <= 0.0 else 0.0

    ows_min = min(p_ore, p_wheat, p_sheep)
    ows_sum = p_ore + p_wheat + p_sheep
    city_min = min(p_ore / 3.0, p_wheat / 2.0)
    road_min = min(p_wood, p_brick)
    sett_min = min(p_wood, p_brick, p_sheep, p_wheat)

    ports = board.get_player_port_resources(player_color)
    has_3to1 = 1.0 if None in ports else 0.0
    p3_x_tot = has_3to1 * total_prod
    specific_ports = [p for p in ports if p is not None]
    num_2to1 = float(len(specific_ports))
    p2_match = sum(prod[p] for p in specific_ports)
    # Effective wildcard output per roll via owned ports vs 4:1 bank.
    wildcard = 0.0
    for r in RESOURCES:
        rate = 2.0 if r in ports else (3.0 if has_3to1 else 4.0)
        wildcard += prod[r] / rate

    # Road & expansion geometry.
    spots_1 = _one_road_buildable_nodes(board, player_color)
    opp_spots_1 = (
        _one_road_buildable_nodes(board, opp_color)
        if opp_color is not None
        else set()
    )
    q1 = sorted(
        (
            _expansion_node_quality(catan_map, port_lookup, nid, prod, ports)
            for nid in spots_1
        ),
        reverse=True,
    )
    best_1 = q1[0] if len(q1) >= 1 else 0.0
    second_1 = q1[1] if len(q1) >= 2 else 0.0
    num_1 = len(spots_1) / 4.0
    contested_1 = float(len(spots_1 & opp_spots_1))

    port_1_match = 0.0
    for nid in spots_1:
        if nid in port_lookup:
            pr = port_lookup[nid]
            if pr not in ports:
                if pr is None:
                    port_1_match = max(port_1_match, 0.25 * total_prod)
                else:
                    port_1_match = max(
                        port_1_match,
                        prod[pr] + catan_map.node_production[nid].get(pr, 0.0),
                    )

    spots_2 = _two_road_buildable_nodes(board, player_color) - spots_1
    best_2 = max(
        (
            _expansion_node_quality(catan_map, port_lookup, nid, prod, ports)
            for nid in spots_2
        ),
        default=0.0,
    )

    # Publicly derived 2nd-settlement starting hand.
    sh = _public_second_settlement_hand(game, player_color)
    sh_total = sum(sh.values()) / 3.0
    sh_wb = float(min(sh["WOOD"], sh["BRICK"]))
    sh_ows = float(min(sh["ORE"], sh["WHEAT"], sh["SHEEP"]))
    sh_ow = (sh["ORE"] + sh["WHEAT"]) / 3.0
    sh_port = sum(sh[p] for p in specific_ports) / 2.0

    return np.array(
        [
            p_wood,
            p_brick,
            p_sheep,
            p_wheat,
            p_ore,
            total_prod,
            prod_min_5,
            num_covered,
            missing_wheat,
            missing_ore,
            missing_wb,
            missing_sheep,
            ows_min,
            ows_sum,
            city_min,
            road_min,
            sett_min,
            has_3to1,
            p3_x_tot,
            num_2to1,
            p2_match,
            wildcard,
            len(numbers) / 6.0,
            num_6_or_8,
            max_single_tile,
            shared_high,
            solo_high,
            best_1,
            second_1,
            num_1,
            best_2,
            port_1_match,
            contested_1,
            sh_total,
            sh_wb,
            sh_ows,
            sh_ow,
            sh_port,
        ],
        dtype=np.float32,
    )


def extract_opening_pair_features(
    game: "Game", color: Color
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(x_me, x_opp, is_seat0)`` strictly from public setup state."""
    enemies = list(get_enemy_colors(game.state.colors, color))
    opp_color = enemies[0] if enemies else None
    x_me = extract_opening_player_features(game, color, opp_color)
    if opp_color is not None:
        x_opp = extract_opening_player_features(game, opp_color, color)
    else:
        x_opp = np.zeros(NUM_OPENING_PLAYER_FEATURES, dtype=np.float32)
    is_seat0 = 1.0 if game.state.colors[0] == color else -1.0
    return x_me, x_opp, is_seat0


class AntisymmetricOpeningValueModel:
    """Fast pure-NumPy zero-sum antisymmetric opening evaluator.

    Guarantees ``score(me, opp, +s) == -score(opp, me, -s)`` by construction.
    """

    def __init__(self, payload: dict) -> None:
        if payload.get("kind") != "opening_value":
            raise ValueError(f"Expected kind='opening_value', got {payload.get('kind')!r}")
        names = tuple(payload["feature_names"])
        if names != OPENING_PLAYER_FEATURE_NAMES:
            raise ValueError("Opening value feature_names mismatch")
        self.arch = str(payload.get("arch", "linear"))
        self.output_scale = float(payload.get("output_scale", 10.0))
        if self.arch != "ensemble":
            self.mean = np.asarray(payload["mean"], dtype=np.float32)
            self.std = np.asarray(payload["std"], dtype=np.float32)
            self.std = np.where(self.std < 1e-6, 1.0, self.std)
        else:
            self.mean = np.zeros(NUM_OPENING_PLAYER_FEATURES, dtype=np.float32)
            self.std = np.ones(NUM_OPENING_PLAYER_FEATURES, dtype=np.float32)

        if self.arch == "linear":
            self.weights = np.asarray(payload["weights"], dtype=np.float32)
            self.seat_weight = float(payload.get("seat_weight", 0.0))
        elif self.arch == "mlp":
            self.layers = [
                (
                    np.asarray(layer["weight"], dtype=np.float32),
                    np.asarray(layer["bias"], dtype=np.float32),
                )
                for layer in payload["layers"]
            ]
        elif self.arch == "ensemble":
            self.members = [
                (float(m.get("weight", 1.0)), AntisymmetricOpeningValueModel(m["model"]))
                for m in payload["members"]
            ]
            w_sum = sum(w for w, _ in self.members)
            if w_sum <= 0.0:
                raise ValueError("Opening value ensemble weights must sum to > 0")
            self.members = [(w / w_sum, mdl) for w, mdl in self.members]
        else:
            raise ValueError(f"Unsupported opening value arch {self.arch!r}")

    @classmethod
    @functools.lru_cache(maxsize=8)
    def load(cls, path: str) -> "AntisymmetricOpeningValueModel":
        resolved = str(Path(path).expanduser().resolve())
        payload = json.loads(Path(resolved).read_text(encoding="utf-8"))
        return cls(payload)

    def _forward_mlp(self, z_a: np.ndarray, z_b: np.ndarray, seat: float) -> float:
        x = np.concatenate([z_a, z_b, z_a - z_b, np.array([seat], dtype=np.float32)])
        for idx, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if idx < len(self.layers) - 1:
                x = np.maximum(x, 0.0)
        return float(x[0])

    def predict_raw(
        self, x_me: np.ndarray, x_opp: np.ndarray, is_seat0: float
    ) -> float:
        if self.arch == "ensemble":
            return float(
                sum(w * mdl.predict_raw(x_me, x_opp, is_seat0) for w, mdl in self.members)
            )
        z_me = (x_me - self.mean) / self.std
        z_opp = (x_opp - self.mean) / self.std
        if self.arch == "linear":
            return float(np.dot(self.weights, z_me - z_opp) + self.seat_weight * is_seat0)
        f_fwd = self._forward_mlp(z_me, z_opp, is_seat0)
        f_rev = self._forward_mlp(z_opp, z_me, -is_seat0)
        return 0.5 * (f_fwd - f_rev)

    def evaluate(self, game: "Game", color: Color) -> float:
        x_me, x_opp, is_seat0 = extract_opening_pair_features(game, color)
        return self.output_scale * self.predict_raw(x_me, x_opp, is_seat0)

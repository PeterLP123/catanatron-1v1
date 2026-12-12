from collections import defaultdict
from typing import Any, Set, Dict, Tuple, List
import functools

import networkx as nx  # type: ignore

from catanatron.models.player import Color
from catanatron.models.map import (
    BASE_MAP_TEMPLATE,
    MINI_MAP_TEMPLATE,
    NUM_NODES,
    CatanMap,
    NodeId,
)
from catanatron.models.enums import FastBuildingType, SETTLEMENT, CITY


# Used to find relationships between nodes and edges
base_map = CatanMap.from_template(BASE_MAP_TEMPLATE)
mini_map = CatanMap.from_template(MINI_MAP_TEMPLATE)
STATIC_GRAPH = nx.Graph()
for tile in base_map.tiles.values():
    STATIC_GRAPH.add_nodes_from(tile.nodes.values())
    STATIC_GRAPH.add_edges_from(tile.edges.values())

# Precomputed adjacency & edge bitmasks for fast road-length DFS without NetworkX overhead.
_CANONICAL_EDGE_BIT: Dict[Tuple[int, int], int] = {
    tuple(sorted(edge)): (1 << idx) for idx, edge in enumerate(STATIC_GRAPH.edges())
}
_STATIC_ADJACENCY: Dict[int, Tuple[Tuple[int, Tuple[int, int], int], ...]] = {
    node: tuple(
        (
            neighbor,
            tuple(sorted((node, neighbor))),
            _CANONICAL_EDGE_BIT[tuple(sorted((node, neighbor)))],
        )
        for neighbor in STATIC_GRAPH.neighbors(node)
    )
    for node in STATIC_GRAPH.nodes()
}


@functools.lru_cache(1)
def get_node_distances():
    return nx.floyd_warshall(STATIC_GRAPH)


@functools.lru_cache(3)  # None, range(54), range(24)
def get_edges(land_nodes=None):
    return list(STATIC_GRAPH.subgraph(land_nodes or range(NUM_NODES)).edges())


class Board:
    """Encapsulates all state information regarding the board.

    Attributes:
        buildings (Dict[NodeId, Tuple[Color, FastBuildingType]]): Mapping from
            node id to building (if there is a building there).
        roads (Dict[EdgeId, Color]): Mapping from edge
            to Color (if there is a road there). Contains inverted
            edges as well for ease of querying.
        connected_components (Dict[Color, List[Set[NodeId]]]): Cache
            datastructure to speed up maintaining longest road computation.
            To be queried by Color. Value is a list of node sets.
        board_buildable_ids (Set[NodeId]): Cache of buildable node ids in board.
        road_color (Color): Color of player with longest road.
        road_length (int): Number of roads of longest road
        robber_coordinate (Coordinate): Coordinate where robber is.
    """

    def __init__(self, catan_map=None, initialize=True):
        self.buildable_subgraph: Any = None
        self.buildable_edges_cache = {}
        self.player_port_resources_cache = {}
        if initialize:
            self.map: CatanMap = catan_map or CatanMap.from_template(
                BASE_MAP_TEMPLATE
            )  # Static State (no need to copy)

            self.buildings: Dict[NodeId, Tuple[Color, FastBuildingType]] = dict()
            self.roads = dict()  # (node_id, node_id) => color

            # color => int{}[] (list of node_id sets) one per component
            #   nodes in sets are incidental (might not be owned by player)
            self.connected_components: Any = defaultdict(list)
            self.board_buildable_ids = set(self.map.land_nodes)
            self.road_lengths = defaultdict(int)
            self.road_color = None
            self.road_length = 0

            # assumes there is at least one desert:
            self.robber_coordinate = filter(
                lambda coordinate: self.map.land_tiles[coordinate].resource is None,
                self.map.land_tiles.keys(),
            ).__next__()

            # Cache buildable subgraph
            self.buildable_subgraph = STATIC_GRAPH.subgraph(self.map.land_nodes)

    def build_settlement(self, color, node_id, initial_build_phase=False):
        """Adds a settlement, and ensures is a valid place to build.

        Args:
            color (Color): player's color
            node_id (int): where to build
            initial_build_phase (bool, optional):
                Whether this is part of initial building phase, so as to skip
                connectedness validation. Defaults to False.
        """
        buildable = self.buildable_node_ids(
            color, initial_build_phase=initial_build_phase
        )
        if node_id not in buildable:
            raise ValueError(
                "Invalid Settlement Placement: not connected and not initial-placement"
            )

        if node_id in self.buildings:
            raise ValueError("Invalid Settlement Placement: a building exists there")

        self.buildings[node_id] = (color, SETTLEMENT)

        previous_road_color = self.road_color
        if initial_build_phase:
            self.connected_components[color].append({node_id})

        # A blocked intersection is still a road endpoint, but can no longer
        # connect two roads or be used to extend the opponent's network.
        blocked = defaultdict(list)
        for neighbor, edge, _ in _STATIC_ADJACENCY[node_id]:
            owner = self.roads.get(edge)
            if owner is not None and owner != color:
                blocked[owner].append(neighbor)
        for owner, neighbors in blocked.items():
            components = self.connected_components[owner]
            index = self._get_connected_component_index(node_id, owner)
            if len(neighbors) == 1:
                components[index].remove(node_id)
                continue

            # A loop can still join the two neighbors via another route.
            del components[index]
            seen = set()
            for neighbor in neighbors:
                if neighbor not in seen:
                    part = self.dfs_walk(neighbor, owner)
                    components.append(part)
                    seen.update(part)
            self.road_lengths[owner] = max(
                _longest_acyclic_path_length(self, part, owner) for part in components
            )
            self._update_longest_road()

        self.board_buildable_ids.discard(node_id)
        for n in STATIC_GRAPH.neighbors(node_id):
            self.board_buildable_ids.discard(n)

        self.buildable_edges_cache = {}  # Reset buildable_edges
        self.player_port_resources_cache = {}  # Reset port resources
        return previous_road_color, self.road_color, self.road_lengths

    def dfs_walk(self, node_id, color):
        """Generates set of nodes that are "connected" to given node.

        Args:
            node_id (int): Where to start search/walk.
            color (Color): Player color asking

        Returns:
            Set[int]: Nodes that are "connected" to this one
                by roads of the color player.
        """
        agenda = [node_id]
        visited = set()
        while agenda:
            node = agenda.pop()
            if node in visited or self.is_enemy_node(node, color):
                continue
            visited.add(node)
            for neighbor, edge, _ in _STATIC_ADJACENCY[node]:
                if neighbor not in visited and self.roads.get(edge) == color:
                    agenda.append(neighbor)
        return visited

    def _update_longest_road(self):
        length = max(self.road_lengths.values(), default=0)
        leaders = [c for c, n in self.road_lengths.items() if n == length and n >= 5]
        # A tied incumbent keeps the award. A tie between challengers leaves it vacant.
        if self.road_color not in leaders:
            self.road_color = leaders[0] if len(leaders) == 1 else None
        self.road_length = length if self.road_color is not None else 0

    def _get_connected_component_index(self, node_id, color):
        for i, component in enumerate(self.connected_components[color]):
            if node_id in component:
                return i

    def build_road(self, color, edge):
        buildable = self.buildable_edges(color)
        inverted_edge = (edge[1], edge[0])
        if edge not in buildable and inverted_edge not in buildable:
            raise ValueError("Invalid Road Placement")

        self.roads[edge] = color
        self.roads[inverted_edge] = color

        # Find connected components corresponding to edge nodes (buildings).
        a, b = edge
        a_index = self._get_connected_component_index(a, color)
        b_index = self._get_connected_component_index(b, color)

        # Extend or merge components
        if a_index is None and not self.is_enemy_node(a, color):
            component = self.connected_components[color][b_index]
            component.add(a)
        elif b_index is None and not self.is_enemy_node(b, color):
            component = self.connected_components[color][a_index]
            component.add(b)
        elif a_index is not None and b_index is not None and a_index != b_index:
            # Merge both components into one and delete the other.
            component = set.union(
                self.connected_components[color][a_index],
                self.connected_components[color][b_index],
            )
            self.connected_components[color][a_index] = component
            del self.connected_components[color][b_index]
        else:
            # In this case, a_index == b_index, which means that the edge
            # is already part of one component. No actions needed.
            chosen_index = a_index if a_index is not None else b_index
            component = self.connected_components[color][chosen_index]

        # find longest path on component under question
        previous_road_color = self.road_color
        candidate_length = _longest_acyclic_path_length(self, component, color)
        self.road_lengths[color] = max(self.road_lengths[color], candidate_length)
        if candidate_length >= 5 and candidate_length > self.road_length:
            self._update_longest_road()

        self.buildable_edges_cache = {}  # Reset buildable_edges
        return previous_road_color, self.road_color, self.road_lengths

    def build_city(self, color, node_id):
        building = self.buildings.get(node_id, None)
        if building is None or building[0] != color or building[1] != SETTLEMENT:
            raise ValueError("Invalid City Placement: no player settlement there")

        self.buildings[node_id] = (color, CITY)

    def buildable_node_ids(self, color: Color, initial_build_phase=False):
        if initial_build_phase:
            return sorted(list(self.board_buildable_ids))

        subgraphs = self.find_connected_components(color)
        nodes = set().union(*subgraphs)
        return sorted(list(nodes.intersection(self.board_buildable_ids)))

    def buildable_edges(self, color: Color):
        """List of (n1,n2) tuples. Edges are in n1 < n2 order."""
        if color in self.buildable_edges_cache:
            return self.buildable_edges_cache[color]

        expandable = set()

        expandable_nodes = set().union(*self.connected_components[color])
        candidate_edges = self.buildable_subgraph.edges(expandable_nodes)
        for edge in candidate_edges:
            if self.get_edge_color(edge) is None:
                expandable.add(tuple(sorted(edge)))

        self.buildable_edges_cache[color] = sorted(expandable)
        return self.buildable_edges_cache[color]

    def get_player_port_resources(self, color):
        """Yields resources (None for 3:1) of ports owned by color"""
        if color in self.player_port_resources_cache:
            return self.player_port_resources_cache[color]

        resources = set()
        for resource, node_ids in self.map.port_nodes.items():
            if any(self.is_friendly_node(node_id, color) for node_id in node_ids):
                resources.add(resource)

        self.player_port_resources_cache[color] = resources
        return resources

    def find_connected_components(self, color: Color):
        """Return connected sets of nodes from which this player can extend roads."""
        return self.connected_components[color]

    def continuous_roads_by_player(self, color: Color):
        paths = []
        components = self.find_connected_components(color)
        for component in components:
            paths.append(longest_acyclic_path(self, component, color))
        return paths

    def copy(self):
        board = Board(self.map, initialize=False)
        board.map = self.map  # reuse since its immutable
        board.buildings = self.buildings.copy()
        board.roads = self.roads.copy()
        board.connected_components = defaultdict(
            list,
            {
                color: [comp.copy() for comp in comps]
                for color, comps in self.connected_components.items()
            },
        )
        board.board_buildable_ids = self.board_buildable_ids.copy()
        board.road_lengths = self.road_lengths.copy()
        board.road_color = self.road_color
        board.road_length = self.road_length

        board.robber_coordinate = self.robber_coordinate
        board.buildable_subgraph = self.buildable_subgraph
        board.buildable_edges_cache = {
            color: edges.copy() for color, edges in self.buildable_edges_cache.items()
        }
        board.player_port_resources_cache = {
            color: ports.copy()
            for color, ports in self.player_port_resources_cache.items()
        }
        return board

    # ===== Helper functions
    def get_node_color(self, node_id):
        # using try-except instead of .get for performance
        try:
            return self.buildings[node_id][0]
        except KeyError:
            return None

    def get_edge_color(self, edge):
        # using try-except instead of .get for performance
        try:
            return self.roads[edge]
        except KeyError:
            return None

    def is_enemy_node(self, node_id, color):
        node_color = self.get_node_color(node_id)
        return node_color is not None and node_color != color

    def is_enemy_road(self, edge, color):
        edge_color = self.get_edge_color(edge)
        return edge_color is not None and self.get_edge_color(edge) != color

    def is_friendly_node(self, node_id, color):
        return self.get_node_color(node_id) == color

    def is_friendly_road(self, edge, color):
        return self.get_edge_color(edge) == color


def _longest_acyclic_path_length(
    board: Board,
    node_set: Set[int],
    color: Color,
    best_path: List[Tuple[int, int]] | None = None,
) -> int:
    """Find the longest edge-simple trail, optionally recording its edges."""
    roads = board.roads
    best = 0
    path = [] if best_path is not None else None

    def dfs(node: int, visited_mask: int, depth: int) -> None:
        nonlocal best
        if depth > best:
            best = depth
            if best_path is not None and path is not None:
                best_path[:] = path
        if node not in node_set:
            return  # Count the road into an enemy building, then stop.
        for neighbor, edge, bit in _STATIC_ADJACENCY[node]:
            if visited_mask & bit or roads.get(edge) != color:
                continue
            if path is not None:
                path.append(edge)
            # Blocked endpoints aren't in the set of starting nodes. Traverse
            # their first edge inward so a trail may have two blocked ends.
            if depth == 0 and neighbor not in node_set:
                dfs(node, bit, 1)
            else:
                dfs(neighbor, visited_mask | bit, depth + 1)
            if path is not None:
                path.pop()

    for start_node in node_set:
        dfs(start_node, 0, 0)
    return best


def longest_acyclic_path(board: Board, node_set: Set[int], color: Color):
    best_path: List[Tuple[int, int]] = []
    _longest_acyclic_path_length(board, node_set, color, best_path)
    return best_path

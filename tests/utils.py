from catanatron.game import Game
from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import BRICK, SHEEP, WHEAT, WOOD, Action, ActionType
from catanatron.state_functions import player_deck_replenish


def build_initial_placements(
    game: Game,
    p0_actions=[0, (0, 1), 2, (1, 2)],
    p1_actions=[24, (24, 25), 26, (25, 26)],
):
    p0_color = game.state.colors[0]
    p1_color = game.state.colors[1]
    game.execute(Action(p0_color, ActionType.BUILD_SETTLEMENT, p0_actions[0]))
    game.execute(Action(p0_color, ActionType.BUILD_ROAD, p0_actions[1]))

    game.execute(Action(p1_color, ActionType.BUILD_SETTLEMENT, p1_actions[0]))
    game.execute(Action(p1_color, ActionType.BUILD_ROAD, p1_actions[1]))
    game.execute(Action(p1_color, ActionType.BUILD_SETTLEMENT, p1_actions[2]))
    game.execute(Action(p1_color, ActionType.BUILD_ROAD, p1_actions[3]))

    game.execute(Action(p0_color, ActionType.BUILD_SETTLEMENT, p0_actions[2]))
    game.execute(Action(p0_color, ActionType.BUILD_ROAD, p0_actions[3]))


def advance_to_play_turn(game: Game):
    game.execute(Action(game.state.current_color(), ActionType.ROLL, None))
    while game.playable_actions[0].action_type in [
        ActionType.DISCARD_RESOURCE,
        ActionType.MOVE_ROBBER,
    ]:
        game.execute(game.playable_actions[0])


def prepare_road_cut(game: Game, *, close_loop: bool):
    """Give seat 1 a legal settlement at node 2 on seat 0's five-road line or loop."""
    build_initial_placements(
        game, p0_actions=[0, (0, 1), 24, (24, 25)], p1_actions=[8, (8, 9), 40, (40, 42)]
    )
    owner, cutter = game.state.colors
    edges = [(1, 2), (2, 3), (3, 4), (4, 5)]
    if close_loop:
        edges.append((0, 5))
    advance_to_play_turn(game)
    for resource in (WOOD, BRICK):
        player_deck_replenish(game.state, owner, resource, len(edges))
    game.playable_actions = generate_playable_actions(game.state)
    for edge in edges:
        game.execute(Action(owner, ActionType.BUILD_ROAD, edge))
    game.execute(Action(owner, ActionType.END_TURN, None))

    advance_to_play_turn(game)
    for resource, count in [(WOOD, 2), (BRICK, 2), (WHEAT, 1), (SHEEP, 1)]:
        player_deck_replenish(game.state, cutter, resource, count)
    game.playable_actions = generate_playable_actions(game.state)
    game.execute(Action(cutter, ActionType.BUILD_ROAD, (2, 9)))
    return Action(cutter, ActionType.BUILD_SETTLEMENT, 2)


def end_turn(game: Game):
    game.execute(Action(game.current_color(), ActionType.END_TURN, None))

"""
Contains Game class which is a thin-wrapper around the State class.
"""

import uuid
import random
import sys
from typing import Sequence, Union, Optional

from catanatron.models.actions import generate_playable_actions
from catanatron.models.enums import Action, ActionPrompt, ActionRecord, ActionType
from catanatron.state import State
from catanatron.apply_action import apply_action
from catanatron.state_functions import player_key, player_has_rolled
from catanatron.models.map import CatanMap, NumberPlacement
from catanatron.models.player import Color, Player

# To timeout RandomRobots from getting stuck...
TURNS_LIMIT = 1000


def is_valid_action(playable_actions, state: State, action: Action) -> bool:
    """True if its a valid action right now. An action is valid
    if its in playable_actions or if its a OFFER_TRADE in the right time."""
    if action.action_type == ActionType.OFFER_TRADE:
        return (
            state.current_color() == action.color
            and state.current_prompt == ActionPrompt.PLAY_TURN
            and player_has_rolled(state, action.color)
            and is_valid_trade(action.value)
        )

    return action in playable_actions


def is_valid_trade(action_value):
    """Checks the value of a OFFER_TRADE does not
    give away resources or trade matching resources.
    """
    offering = action_value[:5]
    asking = action_value[5:]
    if sum(offering) == 0 or sum(asking) == 0:
        return False  # cant give away cards

    for i, j in zip(offering, asking):
        if i > 0 and j > 0:
            return False  # cant trade same resources
    return True


class GameAccumulator:
    """Interface to hook into different game lifecycle events.

    Useful to compute aggregate statistics, log information, etc...
    """

    def __init__(*args, **kwargs):
        pass

    def before(self, game):
        """
        Called when the game is created, no actions have
        been taken by players yet, but the board is decided.
        """
        pass

    def step(self, game_before_action, action):
        """
        Called after each action taken by a player.
        Game should be right before action is taken.
        """
        pass

    def after(self, game):
        """
        Called when the game is finished.

        Check game.winning_color() to see if the game
        actually finished or exceeded turn limit (is None).
        """
        pass


class Game:
    """
    Initializes a map, decides player seating order, and exposes two main
    methods for executing the game (play and play_tick; to advance until
    completion or just by one decision by a player respectively).

    Attributes:
        state (State): Current game state.
        playable_actions (List[Action]): List of playable actions by current player.
    """

    def __init__(
        self,
        players: Sequence[Player],
        seed: Optional[int] = None,
        discard_limit: int = 7,
        friendly_robber: bool = False,
        friendly_robber_vp_threshold: int = 3,
        friendly_robber_use_visible_vp: bool = False,
        vps_to_win: int = 10,
        catan_map: Optional[CatanMap] = None,
        number_placement: NumberPlacement = "official_spiral",
        dice_mode: str = "balanced",
        colonist_1v1: bool = False,
        shuffle_players: bool = True,
        initialize: bool = True,
    ):
        """Creates a game (doesn't run it).

        Args:
            players (List[Player]): list of players, should be at most 4.
            seed (int, optional): Random seed to use (for reproducing games). Defaults to None.
            discard_limit (int, optional): Discard limit to use. Defaults to 7.
            vps_to_win (int, optional): Victory Points needed to win. Defaults to 10.
            catan_map (CatanMap, optional): Map to use. Defaults to None.
            dice_mode (str, optional): "balanced" for Colonist-style deck dice, "uniform"
                for independent fair dice. Defaults to "balanced".
            colonist_1v1 (bool, optional): Apply Colonist.io 1v1 rules (2 players, 15 VP,
                balanced dice, friendly robber at 2 visible VP, safe hand 9). Defaults to False.
            shuffle_players (bool, optional): Randomize supplied player order. Disable when
                the caller explicitly controls first/second seat. Defaults to True.
            friendly_robber_vp_threshold (int, optional): Block robber on opponents below
                this many victory points when friendly robber is on. Defaults to 3.
            friendly_robber_use_visible_vp (bool, optional): Use visible VP for friendly
                robber threshold instead of actual VP (includes hidden dev cards).
            initialize (bool, optional): Whether to initialize. Defaults to True.
        """
        if initialize:
            self.seed = seed if seed is not None else random.randrange(sys.maxsize)
            if colonist_1v1:
                from catanatron.colonist_1v1 import (
                    COLONIST_1V1_SETTINGS,
                    colonist_1v1_game_kwargs,
                    validate_colonist_1v1_players,
                )

                validate_colonist_1v1_players(players)
                colonist_kwargs = colonist_1v1_game_kwargs()
                vps_to_win = colonist_kwargs["vps_to_win"]
                discard_limit = colonist_kwargs["discard_limit"]
                friendly_robber = colonist_kwargs["friendly_robber"]
                friendly_robber_vp_threshold = colonist_kwargs[
                    "friendly_robber_vp_threshold"
                ]
                friendly_robber_use_visible_vp = colonist_kwargs[
                    "friendly_robber_use_visible_vp"
                ]
                dice_mode = colonist_kwargs["dice_mode"]
                if catan_map is None:
                    from catanatron.models.map import build_map

                    catan_map = build_map(
                        COLONIST_1V1_SETTINGS.map_type,
                        COLONIST_1V1_SETTINGS.number_placement,
                        seed=self.seed,
                    )

            random.seed(self.seed)

            # Seeded simulations need stable IDs so regenerated datasets keep
            # identical grouped train/validation splits.
            self.id = f"seed-{seed}" if seed is not None else str(uuid.uuid4())
            self.vps_to_win = vps_to_win
            self.friendly_robber = friendly_robber
            self.colonist_1v1 = colonist_1v1
            self.state = State(
                players,
                catan_map,
                discard_limit=discard_limit,
                friendly_robber=friendly_robber,
                friendly_robber_vp_threshold=friendly_robber_vp_threshold,
                friendly_robber_use_visible_vp=friendly_robber_use_visible_vp,
                number_placement=number_placement,
                dice_mode=dice_mode,
                shuffle_players=shuffle_players,
            )
            self.dice_mode = dice_mode
            self.playable_actions = generate_playable_actions(self.state)

    def play(self, accumulators=[], decide_fn=None):
        """Executes game until a player wins or exceeded TURNS_LIMIT.

        Args:
            accumulators (list[Accumulator], optional): list of Accumulator classes to use.
                Their .consume method will be called with every action, and
                their .finalize method will be called when the game ends (if it ends)
                Defaults to [].
            decide_fn (function, optional): Function to overwrite current player's decision with.
                Defaults to None.
        Returns:
            Color: winning color or None if game exceeded TURNS_LIMIT
        """
        for accumulator in accumulators:
            accumulator.before(self)
        while self.winning_color() is None and self.state.num_turns < TURNS_LIMIT:
            self.play_tick(decide_fn=decide_fn, accumulators=accumulators)
        for accumulator in accumulators:
            accumulator.after(self)
        return self.winning_color()

    def play_tick(self, decide_fn=None, accumulators=[]):
        """Advances game by one ply (player decision).

        Args:
            decide_fn (function, optional): Function to overwrite current player's decision with.
                Defaults to None.

        Returns:
            ActionRecord: representing the executed action
        """
        # Ask Player for action
        player = self.state.current_player()
        action = (
            decide_fn(player, self, self.playable_actions)
            if decide_fn is not None
            else player.decide(self, self.playable_actions)
        )

        # Call accumulator.step here, because we want game_before_action, action
        if len(accumulators) > 0:
            for accumulator in accumulators:
                accumulator.step(self, action)

        # Apply Action, and do Move Generation
        return self.execute(action)

    def execute(
        self,
        action: Action,
        validate_action: bool = True,
        action_record: ActionRecord = None,
    ) -> ActionRecord:
        """Internal call that carries out decided action by player"""
        if validate_action and not is_valid_action(
            self.playable_actions, self.state, action
        ):
            raise ValueError(
                f"{action} not playable right now. playable_actions={self.playable_actions}"
            )

        action_record = apply_action(self.state, action, action_record)
        self.playable_actions = generate_playable_actions(self.state)
        return action_record

    def winning_color(self) -> Union[Color, None]:
        """Gets winning color

        Returns:
            Union[Color, None]: Might be None if game truncated by TURNS_LIMIT
        """
        result = None
        for color in self.state.colors:
            key = player_key(self.state, color)
            if (
                self.state.player_state[f"{key}_ACTUAL_VICTORY_POINTS"]
                >= self.vps_to_win
            ):
                result = color

        return result

    def copy(self) -> "Game":
        """Creates a copy of this Game, that can be modified without
        repercusions on this one (useful for simulations).

        Returns:
            Game: Game copy.
        """
        game_copy = Game(players=[], initialize=False)
        game_copy.seed = self.seed
        game_copy.id = self.id
        game_copy.vps_to_win = self.vps_to_win
        game_copy.friendly_robber = self.friendly_robber
        game_copy.colonist_1v1 = getattr(self, "colonist_1v1", False)
        game_copy.dice_mode = self.dice_mode
        game_copy.state = self.state.copy()
        game_copy.playable_actions = self.playable_actions
        return game_copy

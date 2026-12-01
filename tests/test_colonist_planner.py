from __future__ import annotations

import pytest

from catanatron.cli.cli_players import CLI_PLAYERS, parse_cli_string
from catanatron.colonist_1v1 import create_colonist_1v1_game
from catanatron.models.enums import (
    DEVELOPMENT_CARDS,
    RESOURCES,
    Action,
    ActionPrompt,
    ActionType,
)
from catanatron.models.player import Color
from catanatron.players.colonist_planner import (
    ColonistPlannerPlayer,
    colonist_1v1_leaf_value,
)
from catanatron.players.value import ValueFunctionPlayer
from catanatron.state_functions import player_key


def _advance_past_setup(seed: int = 101):
    p0 = ColonistPlannerPlayer(Color.BLUE)
    p1 = ValueFunctionPlayer(Color.RED)
    game = create_colonist_1v1_game([p0, p1], seed=seed)
    while game.state.is_initial_build_phase and game.winning_color() is None:
        game.play_tick()
    return game, p0, p1


def _scramble_hidden_opponent_state(game, opp_color: Color, variant: int) -> None:
    """Mutate opponent hidden hand mix, hidden dev types, hidden VPs, and deck order
    while keeping every public counter identical."""
    state = game.state
    opp_key = player_key(state, opp_color)

    # 1. Scramble opponent's resource mix while keeping total cards == 8.
    for resource in RESOURCES:
        state.player_state[f"{opp_key}_{resource}_IN_HAND"] = 0
    if variant == 0:
        state.player_state[f"{opp_key}_WOOD_IN_HAND"] = 8
    else:
        state.player_state[f"{opp_key}_ORE_IN_HAND"] = 5
        state.player_state[f"{opp_key}_WHEAT_IN_HAND"] = 3

    # 2. Scramble opponent's hidden dev cards (keeping total dev count == 2 and
    # public VPs identical, while changing opponent's hidden ACTUAL_VICTORY_POINTS).
    for card in DEVELOPMENT_CARDS:
        state.player_state[f"{opp_key}_{card}_IN_HAND"] = 0
    public_vps = state.player_state[f"{opp_key}_VICTORY_POINTS"]
    if variant == 0:
        state.player_state[f"{opp_key}_KNIGHT_IN_HAND"] = 2
        state.player_state[f"{opp_key}_ACTUAL_VICTORY_POINTS"] = public_vps
    else:
        state.player_state[f"{opp_key}_VICTORY_POINT_IN_HAND"] = 2
        state.player_state[f"{opp_key}_ACTUAL_VICTORY_POINTS"] = public_vps + 2

    # 3. Reverse development deck order (unobservable to players).
    if variant == 1:
        state.development_listdeck = list(reversed(state.development_listdeck))


def test_colonist_planner_registered_in_cli():
    assert any(row.code == "P" for row in CLI_PLAYERS)
    players = parse_cli_string("P:6:3,F")
    assert isinstance(players[0], ColonistPlannerPlayer)
    assert players[0].beam_width == 6
    assert players[0].max_depth == 3


def test_planner_never_calls_omniscient_execute_spectrum(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("ColonistPlannerPlayer must never call execute_spectrum")

    monkeypatch.setattr(
        "catanatron.players.tree_search_utils.execute_spectrum", forbidden
    )
    p0 = ColonistPlannerPlayer(Color.BLUE)
    p1 = ValueFunctionPlayer(Color.RED)
    game = create_colonist_1v1_game([p0, p1], seed=7)
    for _ in range(120):
        if game.winning_color() is not None:
            break
        game.play_tick()
    assert p0.stats_summary()["choice_decisions"] > 0


def test_leaf_and_decisions_invariant_to_opponent_hidden_state():
    game, planner, _ = _advance_past_setup(seed=17)
    # Advance until it is BLUE's post-roll PLAY_TURN.
    while game.winning_color() is None:
        if (
            game.state.current_color() == Color.BLUE
            and game.state.current_prompt == ActionPrompt.PLAY_TURN
            and any(a.action_type == ActionType.END_TURN for a in game.playable_actions)
        ):
            break
        game.play_tick()

    # Give BLUE rich options: buy dev card, trade, play Knight, play Monopoly.
    my_key = player_key(game.state, Color.BLUE)
    for resource in RESOURCES:
        game.state.player_state[f"{my_key}_{resource}_IN_HAND"] = 2
    game.state.player_state[f"{my_key}_KNIGHT_IN_HAND"] = 1
    game.state.player_state[f"{my_key}_MONOPOLY_IN_HAND"] = 1
    game.state.player_state[f"{my_key}_KNIGHT_OWNED_AT_START"] = True
    game.state.player_state[f"{my_key}_MONOPOLY_OWNED_AT_START"] = True
    game.playable_actions = game.state.playable_actions = list(
        __import__(
            "catanatron.models.actions", fromlist=["generate_playable_actions"]
        ).generate_playable_actions(game.state)
    )

    g0 = game.copy()
    g1 = game.copy()
    _scramble_hidden_opponent_state(g0, Color.RED, variant=0)
    _scramble_hidden_opponent_state(g1, Color.RED, variant=1)

    assert colonist_1v1_leaf_value(g0, Color.BLUE) == pytest.approx(
        colonist_1v1_leaf_value(g1, Color.BLUE)
    )
    assert planner.decide(g0, list(g0.playable_actions)) == planner.decide(
        g1, list(g1.playable_actions)
    )

    # Also verify MOVE_ROBBER invariance directly.
    from catanatron.models.actions import robber_possibilities

    g0.state.current_prompt = ActionPrompt.MOVE_ROBBER
    g1.state.current_prompt = ActionPrompt.MOVE_ROBBER
    rob0 = robber_possibilities(g0.state, Color.BLUE)
    rob1 = robber_possibilities(g1.state, Color.BLUE)
    assert planner.decide(g0, rob0) == planner.decide(g1, rob1)


def test_leaf_respects_colonist_nine_card_discard_limit():
    game, _, _ = _advance_past_setup(seed=23)
    my_key = player_key(game.state, Color.BLUE)
    for resource in RESOURCES:
        game.state.player_state[f"{my_key}_{resource}_IN_HAND"] = 0

    # 9 cards should incur ZERO discard penalty (only normal card value vs 8 cards).
    game.state.player_state[f"{my_key}_WOOD_IN_HAND"] = 8
    v8 = colonist_1v1_leaf_value(game, Color.BLUE, is_end_of_turn=True)
    game.state.player_state[f"{my_key}_WOOD_IN_HAND"] = 9
    v9 = colonist_1v1_leaf_value(game, Color.BLUE, is_end_of_turn=True)
    game.state.player_state[f"{my_key}_WOOD_IN_HAND"] = 10
    v10 = colonist_1v1_leaf_value(game, Color.BLUE, is_end_of_turn=True)

    assert v9 >= v8
    assert v10 < v9 - 3.0


def test_beam_planner_finds_multi_step_trade_to_city_combo():
    game, planner, _ = _advance_past_setup(seed=31)
    while game.winning_color() is None:
        if (
            game.state.current_color() == Color.BLUE
            and game.state.current_prompt == ActionPrompt.PLAY_TURN
            and any(a.action_type == ActionType.END_TURN for a in game.playable_actions)
        ):
            break
        game.play_tick()

    # Give BLUE 8 WOOD + 1 WHEAT + 2 ORE (cannot build City directly, needs
    # TWO 4:1 maritime trades: 4 WOOD->WHEAT and 4 WOOD->ORE, then BUILD_CITY!).
    my_key = player_key(game.state, Color.BLUE)
    for resource in RESOURCES:
        game.state.player_state[f"{my_key}_{resource}_IN_HAND"] = 0
    game.state.player_state[f"{my_key}_WOOD_IN_HAND"] = 8
    game.state.player_state[f"{my_key}_WHEAT_IN_HAND"] = 1
    game.state.player_state[f"{my_key}_ORE_IN_HAND"] = 2

    from catanatron.models.actions import generate_playable_actions

    actions = generate_playable_actions(game.state)
    game.state.playable_actions = actions
    game.playable_actions = actions

    chosen = planner.decide(game, actions)
    assert chosen.action_type == ActionType.MARITIME_TRADE
    assert chosen.value[0] == "WOOD"
    assert chosen.value[4] in ("WHEAT", "ORE")


def test_planner_completes_full_colonist_1v1_game():
    p0 = ColonistPlannerPlayer(Color.BLUE)
    p1 = ValueFunctionPlayer(Color.RED)
    game = create_colonist_1v1_game([p0, p1], seed=99)
    winner = game.play()
    assert winner in (Color.BLUE, Color.RED)
    summary = p0.stats_summary()
    assert summary["decisions"] > 0
    assert summary["opening_minimax_decisions"] == 2
    assert summary["latency_p95_ms"] is not None


def test_public_card_counter_is_exact_before_discards_and_ignores_discard_identity():
    from catanatron.players.public_belief import estimate_opponent_hand_belief
    from catanatron.state_functions import get_player_freqdeck

    p0 = ColonistPlannerPlayer(Color.BLUE)
    p1 = ValueFunctionPlayer(Color.RED)
    game = create_colonist_1v1_game([p0, p1], seed=123)

    checked_exact = 0
    for _ in range(180):
        if game.winning_color() is not None:
            break
        game.play_tick()
        if game.state.is_initial_build_phase:
            continue
        belief = estimate_opponent_hand_belief(game, Color.BLUE)
        opp_hand = dict(zip(RESOURCES, get_player_freqdeck(game.state, Color.RED)))
        assert sum(belief.expected.values()) == pytest.approx(sum(opp_hand.values()))
        # Before any opponent 7-discard (and without rare bank depletion), exact match!
        opp_discards = sum(
            1
            for rec in game.state.action_records
            if rec.action.action_type == ActionType.DISCARD_RESOURCE
            and rec.action.color == Color.RED
        )
        if opp_discards == 0 and belief.total_cards > 0:
            assert belief.is_exact
            for res in RESOURCES:
                assert belief.expected[res] == pytest.approx(opp_hand[res])
            checked_exact += 1
    assert checked_exact >= 5

    # Verify opponent discard card identity is deliberately ignored (Colonist.io rule).
    g_a = game.copy()
    g_b = game.copy()
    from catanatron.models.enums import ActionRecord

    g_a.state.action_records.append(
        ActionRecord(Action(Color.RED, ActionType.DISCARD_RESOURCE, "WOOD"), "WOOD")
    )
    g_b.state.action_records.append(
        ActionRecord(Action(Color.RED, ActionType.DISCARD_RESOURCE, "ORE"), "ORE")
    )
    b_a = estimate_opponent_hand_belief(g_a, Color.BLUE)
    b_b = estimate_opponent_hand_belief(g_b, Color.BLUE)
    assert b_a.expected == b_b.expected
    assert not b_a.is_exact


def test_cli_flags_allow_toggling_opening_search_and_card_counter():
    players = parse_cli_string("P:8:3:0:0:0,P:10:4:1:1:1")
    v1, v3 = players
    assert isinstance(v1, ColonistPlannerPlayer)
    assert isinstance(v3, ColonistPlannerPlayer)
    assert (v1.opening_search, v1.use_card_counter, v1.opponent_lookahead) == (
        False,
        False,
        False,
    )
    assert (v3.opening_search, v3.use_card_counter, v3.opponent_lookahead) == (
        True,
        True,
        True,
    )


def test_opponent_turn_expectimax_is_strictly_hidden_info_invariant():
    from catanatron.players.colonist_planner import (
        _evaluate_opponent_turn_expectimax,
        _public_roll_probabilities,
    )
    from catanatron.players.public_belief import estimate_opponent_hand_belief

    game, _, _ = _advance_past_setup(seed=77)
    for _ in range(40):
        if game.winning_color() is not None:
            break
        game.play_tick()
        if (
            game.state.current_color() == Color.BLUE
            and game.state.current_prompt == ActionPrompt.PLAY_TURN
            and any(a.action_type == ActionType.END_TURN for a in game.playable_actions)
        ):
            break

    g0 = game.copy()
    g1 = game.copy()
    _scramble_hidden_opponent_state(g0, Color.RED, variant=0)
    _scramble_hidden_opponent_state(g1, Color.RED, variant=1)

    b0 = estimate_opponent_hand_belief(g0, Color.BLUE)
    b1 = estimate_opponent_hand_belief(g1, Color.BLUE)
    assert b0.expected == b1.expected

    r0 = _public_roll_probabilities(g0, Color.RED)
    r1 = _public_roll_probabilities(g1, Color.RED)
    ev0 = _evaluate_opponent_turn_expectimax(g0, Color.BLUE, b0, r0)
    ev1 = _evaluate_opponent_turn_expectimax(g1, Color.BLUE, b1, r1)
    assert ev0 == pytest.approx(ev1)


def test_planner_features_and_learned_leaf_are_hidden_info_invariant(tmp_path):
    import json
    import numpy as np
    from catanatron.players.planner_value import (
        NUM_PLANNER_FEATURES,
        PLANNER_FEATURE_NAMES,
        LearnedPlannerValueModel,
        extract_colonist_1v1_features,
    )

    game, _, _ = _advance_past_setup(seed=88)
    g0 = game.copy()
    g1 = game.copy()
    _scramble_hidden_opponent_state(g0, Color.RED, variant=0)
    _scramble_hidden_opponent_state(g1, Color.RED, variant=1)

    f0 = extract_colonist_1v1_features(g0, Color.BLUE)
    f1 = extract_colonist_1v1_features(g1, Color.BLUE)
    assert f0.shape == (NUM_PLANNER_FEATURES,)
    assert np.allclose(f0, f1)

    model_path = tmp_path / "value_linear.json"
    model_path.write_text(
        json.dumps(
            {
                "kind": "linear",
                "feature_names": list(PLANNER_FEATURE_NAMES),
                "mean": [0.0] * NUM_PLANNER_FEATURES,
                "std": [1.0] * NUM_PLANNER_FEATURES,
                "weights": [0.1] * NUM_PLANNER_FEATURES,
                "bias": 0.0,
                "output_scale": 25.0,
            }
        ),
        encoding="utf-8",
    )
    leaf = LearnedPlannerValueModel.load(model_path).make_leaf_fn()
    assert leaf(g0, Color.BLUE) == pytest.approx(leaf(g1, Color.BLUE))

    p = ColonistPlannerPlayer(Color.BLUE, leaf_model_path=str(model_path))
    assert p.decide(g0, list(g0.playable_actions)) == p.decide(
        g1, list(g1.playable_actions)
    )


def test_optimal_multi_card_discard_preserves_city_combo():
    from catanatron.models.actions import discard_possibilities

    game, planner, _ = _advance_past_setup(seed=44)
    my_key = player_key(game.state, Color.BLUE)
    for r in RESOURCES:
        game.state.player_state[f"{my_key}_{r}_IN_HAND"] = 0
    # 10 cards: exact City (2 WHEAT + 3 ORE) + 5 SHEEP -> must discard 5.
    # Optimal multi-card discard drops all 5 SHEEP to keep the full City!
    game.state.player_state[f"{my_key}_WHEAT_IN_HAND"] = 2
    game.state.player_state[f"{my_key}_ORE_IN_HAND"] = 3
    game.state.player_state[f"{my_key}_SHEEP_IN_HAND"] = 5
    game.state.current_prompt = ActionPrompt.DISCARD
    game.state.current_player_index = game.state.color_to_index[Color.BLUE]
    game.state.discard_counts[game.state.current_player_index] = 5

    actions = discard_possibilities(game.state, Color.BLUE)
    chosen = planner.decide(game, actions)
    assert chosen.action_type == ActionType.DISCARD_RESOURCE
    assert chosen.value == "SHEEP"


def test_port_aware_opening_candidates_preserve_top_ports():
    from catanatron.players.colonist_planner import (
        _node_to_port_resource,
        _select_opening_candidates,
    )

    p0 = ColonistPlannerPlayer(Color.BLUE, port_aware_opening=True)
    p1 = ValueFunctionPlayer(Color.RED)
    game = create_colonist_1v1_game([p0, p1], seed=17)
    actions = list(game.playable_actions)
    port_lookup = _node_to_port_resource(game.state.board.map)

    base = _select_opening_candidates(game, Color.BLUE, actions, k_limit=6, port_slots=0)
    with_ports = _select_opening_candidates(
        game, Color.BLUE, actions, k_limit=6, port_slots=3
    )
    assert len(base) == 6
    assert len(with_ports) == 9
    assert any(a.value in port_lookup for a in with_ports)
    # Must include at least 3 distinct port nodes (either in top-6 or added slots).
    assert sum(1 for a in with_ports if a.value in port_lookup) >= 3


def test_causal_weights_json_loads_and_is_hidden_info_invariant(tmp_path):
    import json

    weights_path = tmp_path / "causal_weights.json"
    weights_path.write_text(
        json.dumps(
            {
                "kind": "causal_weights",
                "weights": {
                    "resource_weights": {
                        "WOOD": 0.95,
                        "BRICK": 1.00,
                        "SHEEP": 0.90,
                        "WHEAT": 1.18,
                        "ORE": 1.14,
                    },
                    "prod_weight": 34.0,
                    "port_mult": 1.2,
                },
            }
        ),
        encoding="utf-8",
    )
    game, _, _ = _advance_past_setup(seed=52)
    g0 = game.copy()
    g1 = game.copy()
    _scramble_hidden_opponent_state(g0, Color.RED, variant=0)
    _scramble_hidden_opponent_state(g1, Color.RED, variant=1)

    p = ColonistPlannerPlayer(
        Color.BLUE, leaf_model_path=str(weights_path), port_aware_opening=True
    )
    assert p._leaf_weights["prod_weight"] == pytest.approx(34.0)
    assert p._leaf_weights["port_mult"] == pytest.approx(1.2)
    assert p.decide(g0, list(g0.playable_actions)) == p.decide(
        g1, list(g1.playable_actions)
    )


def test_ppo_critic_zip_residual_is_hidden_info_invariant(tmp_path):
    import gymnasium as gym
    import numpy as np
    from sb3_contrib import MaskablePPO

    from catanatron.features import get_feature_ordering
    from catanatron.gym.model_schema import (
        build_model_schema,
        checkpoint_schema_path,
        write_model_schema,
    )

    obs_dim = len(get_feature_ordering(2, "BASE", feature_profile="public_derived"))

    class _DummyEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(
                low=-1e6, high=1e6, shape=(obs_dim,), dtype=np.float32
            )
            self.action_space = gym.spaces.Discrete(2)

        def reset(self, *, seed=None, options=None):
            return np.zeros(obs_dim, dtype=np.float32), {}

        def step(self, action):
            return np.zeros(obs_dim, dtype=np.float32), 0.0, True, False, {}

    model = MaskablePPO(
        "MlpPolicy",
        _DummyEnv(),
        n_steps=8,
        batch_size=8,
        n_epochs=1,
        policy_kwargs={"net_arch": [32, 32]},
        device="cpu",
    )
    zip_path = tmp_path / "tiny_ppo.zip"
    model.save(str(zip_path))
    write_model_schema(
        checkpoint_schema_path(zip_path),
        build_model_schema(
            map_type="BASE",
            player_colors=(Color.BLUE, Color.RED),
            feature_profile="public_derived",
            human_visible_obs=False,
        ),
    )

    # CLI spec parsing should wire up the cached PPO critic residual.
    players = parse_cli_string(f"P:10:4:1:1:0:{zip_path}:3.0,F")
    hybrid = players[0]
    assert isinstance(hybrid, ColonistPlannerPlayer)
    assert hybrid._ppo_critic_fn is not None
    assert hybrid.leaf_blend == pytest.approx(3.0)

    baseline = ColonistPlannerPlayer(Color.BLUE)
    game, _, _ = _advance_past_setup(seed=61)
    g0 = game.copy()
    g1 = game.copy()
    _scramble_hidden_opponent_state(g0, Color.RED, variant=0)
    _scramble_hidden_opponent_state(g1, Color.RED, variant=1)

    # Exact hidden-info invariance on both end-of-turn leaf and decide().
    v0 = hybrid._eval_leaf(g0, Color.BLUE, is_end_of_turn=True)
    v1 = hybrid._eval_leaf(g1, Color.BLUE, is_end_of_turn=True)
    assert v0 == pytest.approx(v1)
    assert hybrid.decide(g0, list(g0.playable_actions)) == hybrid.decide(
        g1, list(g1.playable_actions)
    )

    # Residual is applied on end-of-turn leaves and skipped on mid-turn ranking leaves.
    base_mid = baseline._eval_leaf(g0, Color.BLUE, is_end_of_turn=False)
    hyb_mid = hybrid._eval_leaf(g0, Color.BLUE, is_end_of_turn=False)
    assert hyb_mid == pytest.approx(base_mid)

    base_end = baseline._eval_leaf(g0, Color.BLUE, is_end_of_turn=True)
    v_ppo = hybrid._ppo_critic_fn(g0, Color.BLUE)
    assert v0 == pytest.approx(base_end + 3.0 * v_ppo)


def test_opening_value_model_is_antisymmetric_and_hidden_info_invariant(tmp_path):
    import json
    import numpy as np

    from catanatron.players.opening_value import (
        NUM_OPENING_PLAYER_FEATURES,
        OPENING_PLAYER_FEATURE_NAMES,
        AntisymmetricOpeningValueModel,
        extract_opening_pair_features,
    )

    in_dim = 3 * NUM_OPENING_PLAYER_FEATURES + 1
    rng = np.random.default_rng(7)
    w1 = (rng.normal(0.0, 0.1, size=(in_dim, 8))).tolist()
    b1 = np.zeros(8).tolist()
    w2 = (rng.normal(0.0, 0.1, size=(8, 1))).tolist()
    b2 = [0.0]

    model_path = tmp_path / "opening_mlp.json"
    model_path.write_text(
        json.dumps(
            {
                "kind": "opening_value",
                "arch": "mlp",
                "feature_names": list(OPENING_PLAYER_FEATURE_NAMES),
                "mean": [0.0] * NUM_OPENING_PLAYER_FEATURES,
                "std": [1.0] * NUM_OPENING_PLAYER_FEATURES,
                "layers": [
                    {"weight": w1, "bias": b1},
                    {"weight": w2, "bias": b2},
                ],
                "output_scale": 10.0,
            }
        ),
        encoding="utf-8",
    )

    game, _, _ = _advance_past_setup(seed=73)
    g0 = game.copy()
    g1 = game.copy()
    _scramble_hidden_opponent_state(g0, Color.RED, variant=0)
    _scramble_hidden_opponent_state(g1, Color.RED, variant=1)

    x0_me, x0_opp, s0 = extract_opening_pair_features(g0, Color.BLUE)
    x1_me, x1_opp, s1 = extract_opening_pair_features(g1, Color.BLUE)
    assert np.allclose(x0_me, x1_me)
    assert np.allclose(x0_opp, x1_opp)
    assert s0 == s1

    model = AntisymmetricOpeningValueModel.load(str(model_path))
    v_blue_0 = model.evaluate(g0, Color.BLUE)
    v_blue_1 = model.evaluate(g1, Color.BLUE)
    v_red_0 = model.evaluate(g0, Color.RED)
    assert v_blue_0 == pytest.approx(v_blue_1)
    # Exact zero-sum antisymmetry: V(BLUE) == -V(RED).
    assert v_blue_0 == pytest.approx(-v_red_0, abs=1e-6)

    # CLI spec loads and executes full opening minimax cleanly.
    players = parse_cli_string(f"P:10:4:1:1:0:{model_path}:1.0:1,F")
    p_open = players[0]
    assert isinstance(p_open, ColonistPlannerPlayer)
    assert p_open._opening_value_model is not None
    assert p_open.port_aware_opening is True
    fresh_game = create_colonist_1v1_game([p_open, ValueFunctionPlayer(Color.RED)], seed=73)
    chosen = p_open.decide(fresh_game, list(fresh_game.playable_actions))
    assert chosen in fresh_game.playable_actions

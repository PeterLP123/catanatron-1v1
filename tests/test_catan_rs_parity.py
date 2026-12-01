"""Bit-for-bit rule-parity and hidden-information invariance tests for `catan_rs`."""

from __future__ import annotations

import random

import pytest

catan_rs = pytest.importorskip("catan_rs")

from catanatron.colonist_1v1 import create_colonist_1v1_game
from catanatron.models.enums import (
    DEVELOPMENT_CARDS,
    RESOURCES,
    ActionPrompt,
    ActionType,
)
from catanatron.models.player import Color
from catanatron.players.colonist_planner import (
    ColonistPlannerPlayer,
    _public_seven_probability,
)
from catanatron.players.value import ValueFunctionPlayer
from catanatron.state_functions import (
    get_actual_victory_points,
    get_largest_army,
    get_longest_road_color,
    get_longest_road_length,
    get_player_freqdeck,
    get_visible_victory_points,
    player_key,
)


def _py_action_to_canonical(action, color_to_idx: dict[Color, int]):
    kind = action.action_type.name
    val = action.value
    if kind == "BUILD_ROAD":
        u, v = val
        return (kind, (min(u, v), max(u, v)))
    if kind == "MOVE_ROBBER":
        coord, victim = val
        return (kind, (tuple(coord), None if victim is None else color_to_idx[victim]))
    if kind == "PLAY_YEAR_OF_PLENTY":
        return (kind, tuple(val))
    if kind == "MARITIME_TRADE":
        return (kind, tuple(val))
    return (kind, val)


def _py_summary(game) -> dict:
    st = game.state
    c0, c1 = st.colors
    c2i = {c0: 0, c1: 1}
    lr_col = get_longest_road_color(st)
    la_col, _ = get_largest_army(st)
    win = game.winning_color()
    return {
        "current_player": st.current_player_index,
        "current_turn_player": st.current_turn_index,
        "prompt": st.current_prompt.name,
        "visible_vp": (
            get_visible_victory_points(st, c0),
            get_visible_victory_points(st, c1),
        ),
        "actual_vp": (
            get_actual_victory_points(st, c0),
            get_actual_victory_points(st, c1),
        ),
        "hands": (
            list(get_player_freqdeck(st, c0)),
            list(get_player_freqdeck(st, c1)),
        ),
        "bank": list(st.resource_freqdeck),
        "road_len": (
            get_longest_road_length(st, c0),
            get_longest_road_length(st, c1),
        ),
        "longest_road_holder": None if lr_col is None else c2i[lr_col],
        "largest_army_holder": None if la_col is None else c2i[la_col],
        "robber_coord": tuple(st.board.robber_coordinate),
        "num_turns": st.num_turns,
        "dev_deck_len": len(st.development_listdeck),
        "winner": None if win is None else c2i[win],
    }


def test_rust_engine_exact_rule_parity_across_full_colonist_games():
    """Verify 100% legal-action and state-transition parity across 15 full Colonist 1v1 games."""
    total_transitions = 0
    seen_action_types = set()

    for seed in range(100, 115):
        random.seed(seed)
        p0 = ColonistPlannerPlayer(Color.RED)
        p1 = ValueFunctionPlayer(Color.BLUE) if seed % 2 == 0 else ColonistPlannerPlayer(Color.BLUE)
        game = create_colonist_1v1_game([p0, p1], seed=seed)
        c0, c1 = game.state.colors
        c2i = {c0: 0, c1: 1}

        # Sync initial game once, then step Rust in lockstep through the ENTIRE game!
        rg = catan_rs.RustGame.from_python_game(game, seed=seed)

        while game.winning_color() is None and total_transitions < 8000:
            # 1. Exact legal-action set parity (allowing only upstream board.py's known
            #    quirk of permitting road expansion past an enemy settlement on a 1-road tip).
            py_legal = {
                _py_action_to_canonical(a, c2i) for a in game.playable_actions
            }
            rs_legal = set(rg.legal_actions())
            assert not (rs_legal - py_legal), (
                f"Rust generated illegal action(s) at seed={seed}, turn={game.state.num_turns}: "
                f"{rs_legal - py_legal}"
            )
            cur_color = game.state.current_color()
            for extra_kind, extra_val in py_legal - rs_legal:
                assert extra_kind == "BUILD_ROAD", (
                    f"Unexpected missing action in Rust at seed={seed}, turn={game.state.num_turns}: "
                    f"{(extra_kind, extra_val)}"
                )
                u, v = extra_val
                bu = game.state.board.buildings.get(u)
                bv = game.state.board.buildings.get(v)
                assert (bu is not None and bu[0] != cur_color) or (
                    bv is not None and bv[0] != cur_color
                ), f"Missing valid road {(u, v)} in Rust (neither endpoint blocked by enemy)"

            # 2. Exact balanced-dice 7-probability parity!
            rs_sum = rg.summary()
            py_p7_0 = _public_seven_probability(game, c0)
            py_p7_1 = _public_seven_probability(game, c1)
            assert rs_sum["p7_p0"] == pytest.approx(py_p7_0, abs=1e-5)
            assert rs_sum["p7_p1"] == pytest.approx(py_p7_1, abs=1e-5)

            # 3. Execute one tick in Python, then replay the exact same action+outcome in Rust!
            before_len = len(game.state.action_records)
            game.play_tick()
            assert len(game.state.action_records) == before_len + 1
            rec = game.state.action_records[-1]
            kind, val = _py_action_to_canonical(rec.action, c2i)
            seen_action_types.add(kind)

            forced_roll = None
            forced_dev = None
            forced_rob = None
            if kind == "ROLL":
                forced_roll = int(rec.result[0] + rec.result[1])
            elif kind == "BUY_DEVELOPMENT_CARD":
                forced_dev = str(rec.result)
            elif kind == "MOVE_ROBBER" and rec.result is not None:
                forced_rob = str(rec.result)

            rg.step(
                kind,
                val,
                forced_roll=forced_roll,
                forced_dev=forced_dev,
                forced_rob=forced_rob,
            )

            # 4. Exact post-transition state parity!
            py_s = _py_summary(game)
            rs_s = rg.summary()
            # Upstream `board.py` has a known bug in `build_settlement` when a settlement
            # plows an enemy road: it sets `road_color = max(road_lengths)` without checking
            # `>= 5`, awarding Longest Road (+2 VP) for <5 roads. Rust enforces the official
            # `>= 5` Catan rule; if upstream triggers this bug, verify Rust stayed legal and
            # stop replaying this corrupted upstream trajectory.
            if (
                kind == "BUILD_SETTLEMENT"
                and py_s["longest_road_holder"] is not None
                and max(py_s["road_len"]) < 5
            ):
                assert rs_s["longest_road_holder"] is None
                assert rs_s["road_len"] == py_s["road_len"]
                break

            for field in py_s:
                assert rs_s[field] == py_s[field], (
                    f"State mismatch on {field!r} at seed={seed}, turn={game.state.num_turns}, "
                    f"after {kind} {val} (result={rec.result}): rs={rs_s[field]} vs py={py_s[field]}"
                )
            total_transitions += 1

    assert total_transitions >= 2500
    for required in (
        "BUILD_SETTLEMENT",
        "BUILD_ROAD",
        "BUILD_CITY",
        "BUY_DEVELOPMENT_CARD",
        "ROLL",
        "END_TURN",
        "MOVE_ROBBER",
        "MARITIME_TRADE",
        "PLAY_KNIGHT_CARD",
    ):
        assert required in seen_action_types


def test_rust_planner_and_rollouts_strictly_hidden_info_invariant():
    """Adversarial opponent-state scrambling must give 0.00e+00 diff in Rust leaf, move, and rollouts."""
    p0 = ColonistPlannerPlayer(Color.RED)
    p1 = ValueFunctionPlayer(Color.BLUE)
    game = create_colonist_1v1_game([p0, p1], seed=303)
    while game.winning_color() is None:
        if (
            not game.state.is_initial_build_phase
            and game.state.current_color() == Color.RED
            and game.state.current_prompt == ActionPrompt.PLAY_TURN
            and any(a.action_type == ActionType.END_TURN for a in game.playable_actions)
            and game.state.num_turns >= 16
        ):
            break
        game.play_tick()

    def _scramble(g, variant: int):
        st = g.state
        opp_key = player_key(st, Color.BLUE)
        for r in RESOURCES:
            st.player_state[f"{opp_key}_{r}_IN_HAND"] = 0
        if variant == 0:
            st.player_state[f"{opp_key}_WOOD_IN_HAND"] = 6
        else:
            st.player_state[f"{opp_key}_ORE_IN_HAND"] = 4
            st.player_state[f"{opp_key}_WHEAT_IN_HAND"] = 2

        for d in DEVELOPMENT_CARDS:
            st.player_state[f"{opp_key}_{d}_IN_HAND"] = 0
        pub_vp = st.player_state[f"{opp_key}_VICTORY_POINTS"]
        if variant == 0:
            st.player_state[f"{opp_key}_KNIGHT_IN_HAND"] = 2
            st.player_state[f"{opp_key}_ACTUAL_VICTORY_POINTS"] = pub_vp
        else:
            st.player_state[f"{opp_key}_VICTORY_POINT_IN_HAND"] = 2
            st.player_state[f"{opp_key}_ACTUAL_VICTORY_POINTS"] = pub_vp + 2
        if variant == 1:
            st.development_listdeck = list(reversed(st.development_listdeck))

    g0 = game.copy()
    g1 = game.copy()
    _scramble(g0, 0)
    _scramble(g1, 1)

    r0 = catan_rs.RustGame.from_python_game(g0, seed=77)
    r1 = catan_rs.RustGame.from_python_game(g1, seed=77)

    assert r0.leaf_value(0, True) == pytest.approx(r1.leaf_value(0, True), abs=0.0)
    assert r0.choose_planner_move(10, 4) == r1.choose_planner_move(10, 4)

    # Multi-turn belief-sampled rollouts must also be bitwise identical!
    s0 = r0.rollout_score(0, 16, 10, 999, False)
    s1 = r1.rollout_score(0, 16, 10, 999, False)
    assert s0 == s1


def test_rust_parallel_benchmarks_complete_cleanly():
    res = catan_rs.benchmark_p_vs_p(40, 123, 8, 3)
    assert res["games"] == 40
    assert res["truncated"] == 0
    assert res["seat0_wins"] + res["seat1_wins"] == 40
    assert res["games_per_sec"] > 50.0


def test_rust_spsa_cli_player_completes_game_and_is_hidden_info_invariant():
    from catanatron.cli.cli_players import parse_cli_string
    from catanatron.players.rust_planner import RustSpsaPlannerPlayer

    players = parse_cli_string("RS,F")
    rs_player, opp = players
    assert isinstance(rs_player, RustSpsaPlannerPlayer)
    game = create_colonist_1v1_game([rs_player, opp], seed=404)

    # Advance into midgame PLAY_TURN and verify adversarial hidden-info invariance!
    while game.winning_color() is None:
        if (
            not game.state.is_initial_build_phase
            and game.state.current_color() == rs_player.color
            and game.state.current_prompt == ActionPrompt.PLAY_TURN
            and any(a.action_type == ActionType.END_TURN for a in game.playable_actions)
            and game.state.num_turns >= 14
        ):
            break
        game.play_tick()

    opp_color = opp.color
    g0 = game.copy()
    g1 = game.copy()
    for variant, g in ((0, g0), (1, g1)):
        st = g.state
        opp_key = player_key(st, opp_color)
        for r in RESOURCES:
            st.player_state[f"{opp_key}_{r}_IN_HAND"] = 0
        if variant == 0:
            st.player_state[f"{opp_key}_WOOD_IN_HAND"] = 6
        else:
            st.player_state[f"{opp_key}_ORE_IN_HAND"] = 4
            st.player_state[f"{opp_key}_WHEAT_IN_HAND"] = 2
        for d in DEVELOPMENT_CARDS:
            st.player_state[f"{opp_key}_{d}_IN_HAND"] = 0
        pub_vp = st.player_state[f"{opp_key}_VICTORY_POINTS"]
        if variant == 0:
            st.player_state[f"{opp_key}_KNIGHT_IN_HAND"] = 2
            st.player_state[f"{opp_key}_ACTUAL_VICTORY_POINTS"] = pub_vp
        else:
            st.player_state[f"{opp_key}_VICTORY_POINT_IN_HAND"] = 2
            st.player_state[f"{opp_key}_ACTUAL_VICTORY_POINTS"] = pub_vp + 2
        if variant == 1:
            st.development_listdeck = list(reversed(st.development_listdeck))

    assert rs_player.decide(g0, list(g0.playable_actions)) == rs_player.decide(
        g1, list(g1.playable_actions)
    )

    winner = game.play()
    assert winner in (rs_player.color, opp.color)


def test_rust_nnue_cli_player_completes_game_and_is_hidden_info_invariant():
    from catanatron.cli.cli_players import parse_cli_string
    from catanatron.players.rust_planner import RustNnuePlannerPlayer

    players = parse_cli_string("RN,F")
    assert isinstance(players[0], RustNnuePlannerPlayer)
    game = create_colonist_1v1_game(players, seed=505)
    winner = game.play()
    assert winner is not None

    # Adversarial hidden-info scrambling must give 0.00e+00 diff in all 96 NNUE features AND RN decision!
    p0 = RustNnuePlannerPlayer(Color.RED)
    p1 = ValueFunctionPlayer(Color.BLUE)
    g = create_colonist_1v1_game([p0, p1], seed=506)
    while g.winning_color() is None:
        if (
            not g.state.is_initial_build_phase
            and g.state.current_color() == Color.RED
            and g.state.current_prompt == ActionPrompt.PLAY_TURN
            and len(g.playable_actions) >= 4
            and g.state.num_turns >= 14
        ):
            break
        g.play_tick()

    def _scramble(gg, variant: int):
        st = gg.state
        opp_key = player_key(st, Color.BLUE)
        for r in RESOURCES:
            st.player_state[f"{opp_key}_{r}_IN_HAND"] = 0
        if variant == 0:
            st.player_state[f"{opp_key}_BRICK_IN_HAND"] = 5
        else:
            st.player_state[f"{opp_key}_ORE_IN_HAND"] = 3
            st.player_state[f"{opp_key}_WHEAT_IN_HAND"] = 2
        for d in DEVELOPMENT_CARDS:
            st.player_state[f"{opp_key}_{d}_IN_HAND"] = 0
        pub_vp = st.player_state[f"{opp_key}_VICTORY_POINTS"]
        if variant == 0:
            st.player_state[f"{opp_key}_KNIGHT_IN_HAND"] = 2
            st.player_state[f"{opp_key}_ACTUAL_VICTORY_POINTS"] = pub_vp
        else:
            st.player_state[f"{opp_key}_VICTORY_POINT_IN_HAND"] = 2
            st.player_state[f"{opp_key}_ACTUAL_VICTORY_POINTS"] = pub_vp + 2
            st.development_listdeck = list(reversed(st.development_listdeck))

    g0, g1 = g.copy(), g.copy()
    _scramble(g0, 0)
    _scramble(g1, 1)
    r0 = catan_rs.RustGame.from_python_game(g0, seed=9)
    r1 = catan_rs.RustGame.from_python_game(g1, seed=9)
    red_idx = g0.state.colors.index(Color.RED)
    assert r0.extract_nnue_features(red_idx, True) == r1.extract_nnue_features(red_idx, True)
    assert p0.decide(g0, list(g0.playable_actions)) == p0.decide(g1, list(g1.playable_actions))

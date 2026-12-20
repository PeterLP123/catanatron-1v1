"""High-speed hidden-information-safe Rust SPSA Colonist 1v1 player (`RS`).

Combines:
- Optional antisymmetric opening value net + port-aware opening minimax (Run 70)
  for initial setup placements, and
- `catan_rs`'s 39-parameter Stockfish-style self-play SPSA beam planner for
  midgame & endgame play (100% hidden-information safe, zero opponent-hand peeking).
"""

from __future__ import annotations

import functools
import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING

from catanatron.models.player import Color, Player

if TYPE_CHECKING:
    from catanatron.game import Game
    from catanatron.models.enums import Action

DEFAULT_SPSA_PARAMS_PATH = Path(__file__).with_name("spsa_leaf_params_v1.json")
DEFAULT_HYBRID_SPSA_PARAMS_PATH = Path(__file__).with_name("spsa_leaf_params_v2_hybrid.json")
DEFAULT_MID_NNUE_PATH = Path(__file__).with_name("nnue_mid_v4_ba_ens5.json.gz")
DEFAULT_OPEN_NNUE_PATH = Path(__file__).with_name("nnue_open_v4_ba_ens5.json.gz")
FAST_MID_NNUE_PATH = Path(__file__).with_name("nnue_mid_v4_fast.json.gz")
FAST_OPEN_NNUE_PATH = Path(__file__).with_name("nnue_open_v4_fast.json.gz")


def _require_rust_extension(code: str) -> None:
    try:
        # Import a symbol because the source directory is also a namespace package.
        from catan_rs import RustGame  # noqa: F401
    except ImportError as exc:
        raise ValueError(
            f"Player {code} requires the compiled catan_rs extension. "
            "Run `python -m pip install ./catan_rs` from the repository root."
        ) from exc


def _build_rust_nnue(cfg: dict):
    import catan_rs

    act = cfg.get("activation", 0)
    if isinstance(act, str):
        act = 1 if act.lower() == "screlu" else 0
    b3_phases = [float(x) for x in cfg["b3_phases"]] if cfg.get("b3_phases") else None
    return catan_rs.RustNnue(
        int(cfg["h1"]),
        int(cfg["h2"]),
        [float(x) for x in cfg["w1"]],
        [float(x) for x in cfg["b1"]],
        [float(x) for x in cfg["w2"]],
        [float(x) for x in cfg["b2"]],
        [float(x) for x in cfg["w3"]],
        float(cfg.get("b3", 0.0)),
        [float(x) for x in cfg["w_skip"]] if cfg.get("w_skip") else None,
        int(act),
        b3_phases,
    )


@functools.lru_cache(maxsize=12)
def _load_rust_nnue(path: str):
    import catan_rs

    p = Path(path).expanduser().resolve()
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "models" in payload:
        return catan_rs.RustNnueEnsemble([_build_rust_nnue(m) for m in payload["models"]])
    return _build_rust_nnue(payload)


def _match_playable_action(playable_actions: list["Action"], kind: str, val, c2i: dict) -> "Action":
    for action in playable_actions:
        ak = action.action_type.name
        av = action.value
        if ak == "BUILD_ROAD":
            av = (min(av), max(av))
        elif ak == "MOVE_ROBBER":
            av = (tuple(av[0]), None if av[1] is None else c2i[av[1]])
        elif ak in ("PLAY_YEAR_OF_PLENTY", "MARITIME_TRADE"):
            av = tuple(av)
        if ak == kind and av == val:
            return action
    raise RuntimeError(
        f"Rust planner returned {kind} {val!r}, which did not match any of "
        f"the {len(playable_actions)} legal Python actions"
    )


@functools.lru_cache(maxsize=8)
def _load_spsa_params(path: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    payload = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
    if "mid_params" in payload:
        open_p = tuple(float(x) for x in payload.get("open_params", payload["mid_params"]))
        mid_p = tuple(float(x) for x in payload["mid_params"])
        return open_p, mid_p
    params = tuple(float(x) for x in payload["params"])
    return params, params


class RustSpsaPlannerPlayer(Player):
    """CLI code `RS`: Rust SPSA beam planner with optional opening value network."""

    def __init__(
        self,
        color: Color,
        params_path: str | None = None,
        opening_model_path: str | None = None,
        beam_width: int = 12,
        max_depth: int = 4,
    ) -> None:
        super().__init__(color)
        _require_rust_extension("RS")

        resolved_params = (
            str(DEFAULT_SPSA_PARAMS_PATH)
            if params_path in (None, "", "None", "none", "default")
            else str(params_path)
        )
        self.params_path = resolved_params
        self.open_params, self.mid_params = _load_spsa_params(resolved_params)
        self.beam_width = max(1, int(beam_width))
        self.max_depth = max(1, int(max_depth))
        self.opening_model_path = (
            str(opening_model_path)
            if opening_model_path not in (None, "", "None", "none")
            else None
        )
        self._opening_planner = None
        if self.opening_model_path is not None:
            from catanatron.players.colonist_planner import ColonistPlannerPlayer

            self._opening_planner = ColonistPlannerPlayer(
                color,
                leaf_model_path=self.opening_model_path,
                leaf_blend=1.0,
                port_aware_opening=True,
            )

    def decide(self, game: "Game", playable_actions: list["Action"]) -> "Action":
        if len(playable_actions) <= 1:
            return playable_actions[0]

        if game.state.is_initial_build_phase and self._opening_planner is not None:
            return self._opening_planner.decide(game, playable_actions)

        import catan_rs

        c0, c1 = game.state.colors
        c2i = {c0: 0, c1: 1}
        rg = catan_rs.RustGame.from_python_game(game, seed=1)
        params = self.open_params if game.state.is_initial_build_phase else self.mid_params
        kind, val = rg.choose_planner_move_params(list(params), self.beam_width, self.max_depth)

        return _match_playable_action(playable_actions, kind, val, c2i)


class RustNnuePlannerPlayer(Player):
    """CLI code `RN`: 100% Rust-native Stockfish-style NNUE Ensemble + SPSA hybrid beam planner.

    Defaults to Run 80 Gen-11 224-feature 5-model SWA Born-Again Midgame NNUE Ensemble and
    5-model Antisymmetric Opening NNUE Ensemble (distilled from a 10-model Super-Teacher on
    8.04M self-play positions + 430k opening games), paired with Adam-SPSA residual v2 weights,
    opening initial-road minimax (`eval_opening_roads=True`), EndTurn-consistent Knight/Monopoly
    evaluation (`tactical_endturn_fix=True`), and `Beam 24x6`.
    Pass `RN:fast:fast` for the single-net `512x192` + `384x128` distilled model.
    Strictly hidden-information safe.
    """

    def __init__(
        self,
        color: Color,
        mid_nnue_path: str | None = None,
        open_nnue_path: str | None = None,
        nnue_weight: float = 26.6163,
        open_nnue_weight: float = 22.0,
        beam_width: int = 24,
        max_depth: int = 6,
        params_path: str | None = None,
        spsa_weight: float = 0.7375,
        open_spsa_weight: float = 0.0,
        steal_bonus: float = 1.3384,
        preroll_knight_thresh: float = 0.7552,
        eval_opening_roads: bool = True,
        tactical_endturn_fix: bool = True,
        exp_topk: int = 0,
        exp_margin: float = 3.0,
        exp_blend: float = 0.5,
    ) -> None:
        super().__init__(color)
        _require_rust_extension("RN")

        resolved_params = (
            str(DEFAULT_HYBRID_SPSA_PARAMS_PATH)
            if params_path in (None, "", "None", "none", "default")
            else str(params_path)
        )
        self.open_params, self.mid_params = _load_spsa_params(resolved_params)
        self._mid_params_list = list(self.mid_params)
        self._open_params_list = list(self.open_params)

        if mid_nnue_path in (None, "", "None", "none", "default"):
            resolved_mid = str(DEFAULT_MID_NNUE_PATH)
        elif str(mid_nnue_path).lower() == "fast":
            resolved_mid = str(FAST_MID_NNUE_PATH)
        else:
            resolved_mid = str(mid_nnue_path)

        if open_nnue_path in (None, "", "None", "none", "default"):
            resolved_open = str(DEFAULT_OPEN_NNUE_PATH)
        elif str(open_nnue_path).lower() == "fast":
            resolved_open = str(FAST_OPEN_NNUE_PATH)
        else:
            resolved_open = str(open_nnue_path)

        self.mid_nnue_path = resolved_mid
        self.open_nnue_path = resolved_open
        self._mid_nnue = _load_rust_nnue(resolved_mid)
        self._open_nnue = _load_rust_nnue(resolved_open)
        self.spsa_weight = float(spsa_weight)
        self.nnue_weight = float(nnue_weight)
        self.open_spsa_weight = float(open_spsa_weight)
        self.open_nnue_weight = float(open_nnue_weight)
        self.beam_width = max(1, int(beam_width))
        self.max_depth = max(1, int(max_depth))
        self.steal_bonus = float(steal_bonus)
        self.preroll_knight_thresh = float(preroll_knight_thresh)
        self.eval_opening_roads = (
            str(eval_opening_roads).lower() not in ("0", "false", "no")
            if isinstance(eval_opening_roads, str)
            else bool(eval_opening_roads)
        )
        self.tactical_endturn_fix = (
            str(tactical_endturn_fix).lower() not in ("0", "false", "no")
            if isinstance(tactical_endturn_fix, str)
            else bool(tactical_endturn_fix)
        )
        self.exp_topk = max(0, int(exp_topk))
        self.exp_margin = float(exp_margin)
        self.exp_blend = float(exp_blend)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_mid_nnue", None)
        state.pop("_open_nnue", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._mid_nnue = _load_rust_nnue(self.mid_nnue_path)
        self._open_nnue = _load_rust_nnue(self.open_nnue_path)

    def decide(self, game: "Game", playable_actions: list["Action"]) -> "Action":
        if len(playable_actions) <= 1:
            return playable_actions[0]

        import catan_rs

        c0, c1 = game.state.colors
        c2i = {c0: 0, c1: 1}
        rg = catan_rs.RustGame.from_python_game(game, seed=1)
        kind, val = rg.choose_hybrid_move(
            self._mid_params_list,
            open_params=self._open_params_list,
            mid_nnue=self._mid_nnue,
            open_nnue=self._open_nnue,
            spsa_weight=self.spsa_weight,
            nnue_weight=self.nnue_weight,
            open_spsa_weight=self.open_spsa_weight,
            open_nnue_weight=self.open_nnue_weight,
            beam_width=self.beam_width,
            max_depth=self.max_depth,
            exp_topk=self.exp_topk,
            exp_margin=self.exp_margin,
            exp_blend=self.exp_blend,
            steal_bonus=self.steal_bonus,
            preroll_knight_thresh=self.preroll_knight_thresh,
            eval_opening_roads=self.eval_opening_roads,
            tactical_endturn_fix=self.tactical_endturn_fix,
        )
        return _match_playable_action(playable_actions, kind, val, c2i)

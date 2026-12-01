"""High-speed hidden-information-safe Rust SPSA Colonist 1v1 player (`RS`).

Combines:
- Optional antisymmetric opening value net + port-aware opening minimax (Run 70)
  for initial setup placements, and
- `catan_rs`'s 39-parameter Stockfish-style self-play SPSA beam planner for
  midgame & endgame play (100% hidden-information safe, zero opponent-hand peeking).
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import TYPE_CHECKING

from catanatron.models.player import Color, Player
from catanatron.players.colonist_planner import ColonistPlannerPlayer

if TYPE_CHECKING:
    from catanatron.game import Game
    from catanatron.models.enums import Action

DEFAULT_SPSA_PARAMS_PATH = Path(__file__).with_name("spsa_leaf_params_v1.json")
DEFAULT_MID_NNUE_PATH = Path(__file__).with_name("nnue_mid_v2_ens5.json")
DEFAULT_OPEN_NNUE_PATH = Path(__file__).with_name("nnue_open_v2_ens5.json")


def _build_rust_nnue(cfg: dict):
    import catan_rs

    return catan_rs.RustNnue(
        int(cfg["h1"]),
        int(cfg["h2"]),
        [float(x) for x in cfg["w1"]],
        [float(x) for x in cfg["b1"]],
        [float(x) for x in cfg["w2"]],
        [float(x) for x in cfg["b2"]],
        [float(x) for x in cfg["w3"]],
        float(cfg["b3"]),
        [float(x) for x in cfg["w_skip"]] if cfg.get("w_skip") else None,
    )


@functools.lru_cache(maxsize=8)
def _load_rust_nnue(path: str):
    import catan_rs

    payload = json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8"))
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
    return playable_actions[0]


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
        try:
            import catan_rs  # noqa: F401
        except ImportError as exc:
            raise ValueError(
                "Player RS requires the compiled `catan_rs` Rust extension; "
                "build it with `maturin develop --release --manifest-path catan_rs/Cargo.toml`"
            ) from exc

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
        self._opening_planner: ColonistPlannerPlayer | None = (
            ColonistPlannerPlayer(
                color,
                leaf_model_path=self.opening_model_path,
                leaf_blend=1.0,
                port_aware_opening=True,
            )
            if self.opening_model_path is not None
            else None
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

    Defaults to Run 73 Gen-3 132-feature 5-model Midgame NNUE Ensemble and 5-model
    Antisymmetric Opening NNUE Ensemble blended with the SPSA prior inside `catan_rs`.
    Strictly hidden-information safe.
    """

    def __init__(
        self,
        color: Color,
        mid_nnue_path: str | None = None,
        open_nnue_path: str | None = None,
        nnue_weight: float = 18.0,
        open_nnue_weight: float = 20.0,
        beam_width: int = 12,
        max_depth: int = 4,
        params_path: str | None = None,
        spsa_weight: float = 1.0,
        open_spsa_weight: float = 0.5,
    ) -> None:
        super().__init__(color)
        try:
            import catan_rs  # noqa: F401
        except ImportError as exc:
            raise ValueError(
                "Player RN requires the compiled `catan_rs` Rust extension; "
                "build it with `maturin develop --release --manifest-path catan_rs/Cargo.toml`"
            ) from exc

        resolved_params = (
            str(DEFAULT_SPSA_PARAMS_PATH)
            if params_path in (None, "", "None", "none", "default")
            else str(params_path)
        )
        self.open_params, self.mid_params = _load_spsa_params(resolved_params)
        self._mid_params_list = list(self.mid_params)
        self._open_params_list = list(self.open_params)

        resolved_mid = (
            str(DEFAULT_MID_NNUE_PATH)
            if mid_nnue_path in (None, "", "None", "none", "default")
            else str(mid_nnue_path)
        )
        resolved_open = (
            str(DEFAULT_OPEN_NNUE_PATH)
            if open_nnue_path in (None, "", "None", "none", "default")
            else str(open_nnue_path)
        )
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
        )
        return _match_playable_action(playable_actions, kind, val, c2i)

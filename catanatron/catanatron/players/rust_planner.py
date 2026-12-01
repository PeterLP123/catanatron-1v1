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

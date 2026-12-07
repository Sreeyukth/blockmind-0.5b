"""Text rendering of observations (docs/rules.md §12). Prompt format is finalised in M3."""

from __future__ import annotations

from .board import VISIBLE_HEIGHT, WIDTH
from .environment import Observation


def render_observation(obs: Observation) -> str:
    lines = [
        "GAME: TETRIS",
        f"BOARD_WIDTH: {WIDTH}",
        f"BOARD_HEIGHT: {VISIBLE_HEIGHT}",
        "",
        "BOARD:",
        *obs.board,
        "",
        f"CURRENT_PIECE: {obs.current_piece}",
        f"NEXT_PIECE: {obs.next_piece}",
        "",
        "LEGAL_ACTIONS:",
        *(
            f"{i}: rotation={a.rotation}, column={a.column}"
            for i, a in enumerate(obs.legal_actions, start=1)
        ),
        "",
        "Choose exactly one legal action ID.",
    ]
    return "\n".join(lines)

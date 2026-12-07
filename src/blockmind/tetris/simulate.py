"""Side-effect-free placement simulation from an observation (docs/evaluation_protocol.md §2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from . import board as B
from .environment import IllegalActionError, Placement, legal_placements
from .pieces import shape_info


@dataclass(frozen=True)
class SimResult:
    board: tuple[str, ...]
    lines_cleared: int
    topped_out: bool


def full_masks(rows: Sequence[str]) -> list[int]:
    """20 visible rows -> 24 row masks (hidden rows empty)."""
    return [0] * B.HIDDEN_ROWS + B.rows_to_masks(rows)


def place_masks(masks: Sequence[int], piece: str, placement: Placement, row: int) -> tuple[list[int], int, bool]:
    """Lock `piece` at the given landing `row`, clear lines. Returns (new masks, lines, topped_out)."""
    out = list(masks)
    B.lock(out, shape_info(piece, placement.rotation), row, placement.column)
    cleared = B.clear_lines(out)
    return out, cleared, B.hidden_occupied(out)


def simulate(board: Sequence[str], piece: str, placement: Placement) -> SimResult:
    masks = full_masks(board)
    legal = legal_placements(masks, piece)
    if placement not in legal:
        raise IllegalActionError(f"{placement!r} is not legal for piece {piece}")
    out, cleared, topped = place_masks(masks, piece, placement, legal[placement])
    return SimResult(B.masks_to_rows(out[B.HIDDEN_ROWS :]), cleared, topped)

"""Tetromino definitions and rotations (docs/rules.md §2)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

PIECES: tuple[str, ...] = ("I", "O", "T", "S", "Z", "J", "L")

# Spawn orientation (rotation 0), drawn top to bottom.
_SPAWN: dict[str, tuple[str, ...]] = {
    "I": ("####",),
    "O": ("##", "##"),
    "T": (".#.", "###"),
    "S": (".##", "##."),
    "Z": ("##.", ".##"),
    "J": ("#..", "###"),
    "L": ("..#", "###"),
}

Cells = tuple[tuple[int, int], ...]


def _normalise(cells: set[tuple[int, int]]) -> Cells:
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    return tuple(sorted((r - min_r, c - min_c) for r, c in cells))


def _rotate_cw(cells: Cells) -> Cells:
    # (r, c) -> (c, max_r - r) is a 90-degree clockwise turn.
    max_r = max(r for r, _ in cells)
    return _normalise({(c, max_r - r) for r, c in cells})


@cache
def piece_shape(piece: str, rotation: int) -> Cells:
    """Normalised (row, col) offsets of `piece` at `rotation`, sorted ascending."""
    if piece not in _SPAWN:
        raise ValueError(f"unknown piece {piece!r}")
    if rotation not in (0, 1, 2, 3):
        raise ValueError(f"rotation must be 0-3, got {rotation!r}")
    cells = _normalise(
        {(r, c) for r, row in enumerate(_SPAWN[piece]) for c, ch in enumerate(row) if ch == "#"}
    )
    for _ in range(rotation):
        cells = _rotate_cw(cells)
    return cells


@dataclass(frozen=True)
class ShapeInfo:
    cells: Cells
    width: int
    height: int
    row_masks: tuple[int, ...]  # bit c set = column c occupied, for column offset 0


@cache
def shape_info(piece: str, rotation: int) -> ShapeInfo:
    cells = piece_shape(piece, rotation)
    height = max(r for r, _ in cells) + 1
    width = max(c for _, c in cells) + 1
    masks = [0] * height
    for r, c in cells:
        masks[r] |= 1 << c
    return ShapeInfo(cells=cells, width=width, height=height, row_masks=tuple(masks))

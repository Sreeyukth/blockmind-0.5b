"""Board geometry, dropping, line clearing and board features (docs/rules.md §1, §3, §5, §9).

A board is a list of 24 ints, one per row, top (row 0) to bottom (row 23).
Bit c of a row is column c. Rows 0-3 are hidden; rows 4-23 are visible.
"""

from __future__ import annotations

from collections.abc import Sequence

from .pieces import ShapeInfo

WIDTH = 10
VISIBLE_HEIGHT = 20
HIDDEN_ROWS = 4
TOTAL_HEIGHT = VISIBLE_HEIGHT + HIDDEN_ROWS
FULL_ROW = (1 << WIDTH) - 1

LINE_SCORES = (0, 100, 300, 500, 800)


def empty_board() -> list[int]:
    return [0] * TOTAL_HEIGHT


def fits(board: Sequence[int], shape: ShapeInfo, row: int, column: int) -> bool:
    if row < 0 or row + shape.height > TOTAL_HEIGHT:
        return False
    for i, mask in enumerate(shape.row_masks):
        if board[row + i] & (mask << column):
            return False
    return True


def drop_row(board: Sequence[int], shape: ShapeInfo, column: int) -> int:
    """Row of the shape's top edge after a straight drop from row 0.

    Caller guarantees the shape fits at row 0 (hidden rows are empty while
    a piece is being placed; see rules §3, §6).
    """
    row = 0
    while fits(board, shape, row + 1, column):
        row += 1
    return row


def locked_cells(shape: ShapeInfo, row: int, column: int) -> frozenset[tuple[int, int]]:
    return frozenset((row + r, column + c) for r, c in shape.cells)


def lock(board: list[int], shape: ShapeInfo, row: int, column: int) -> None:
    for i, mask in enumerate(shape.row_masks):
        board[row + i] |= mask << column


def clear_lines(board: list[int]) -> int:
    """Remove full rows in place; return how many were cleared."""
    kept = [r for r in board if r != FULL_ROW]
    cleared = len(board) - len(kept)
    if cleared:
        board[:] = [0] * cleared + kept
    return cleared


def hidden_occupied(board: Sequence[int]) -> bool:
    return any(board[:HIDDEN_ROWS])


def rows_to_masks(rows: Sequence[str]) -> list[int]:
    """20 visible rows of '.'/'#' (top to bottom) -> 20 row masks."""
    if len(rows) != VISIBLE_HEIGHT:
        raise ValueError(f"expected {VISIBLE_HEIGHT} rows, got {len(rows)}")
    masks = []
    for i, row in enumerate(rows):
        if len(row) != WIDTH or set(row) - {".", "#"}:
            raise ValueError(f"row {i} must be {WIDTH} chars of '.'/'#', got {row!r}")
        masks.append(sum(1 << c for c, ch in enumerate(row) if ch == "#"))
    return masks


def masks_to_rows(masks: Sequence[int]) -> tuple[str, ...]:
    return tuple("".join("#" if m >> c & 1 else "." for c in range(WIDTH)) for m in masks)


def features_from_masks(visible: Sequence[int]) -> dict:
    """Features of the 20 visible row masks (rules §9). Scans rows top to bottom once."""
    heights = [0] * WIDTH
    seen = 0  # columns that have an occupied cell at or above the current row
    holes = 0
    for r, m in enumerate(visible):
        new = m & ~seen
        if new:
            h = VISIBLE_HEIGHT - r
            c = 0
            while new:
                if new & 1:
                    heights[c] = h
                new >>= 1
                c += 1
            seen |= m
        holes += (seen & ~m).bit_count()
    return {
        "column_heights": heights,
        "aggregate_height": sum(heights),
        "max_height": max(heights),
        "holes": holes,
        "bumpiness": sum(abs(heights[c] - heights[c + 1]) for c in range(WIDTH - 1)),
    }


def board_features(rows: Sequence[str]) -> dict:
    """Board features of 20 visible rows (rules §9)."""
    return features_from_masks(rows_to_masks(rows))

"""Piece shapes, normalisation and rotation counts (docs/rules.md §2, §10)."""

import pytest

from blockmind.tetris import PIECES, piece_shape

# Rotation 0 as drawn in §2.
SPAWN_ART = {
    "I": ["####"],
    "O": ["##", "##"],
    "T": [".#.", "###"],
    "S": [".##", "##."],
    "Z": ["##.", ".##"],
    "J": ["#..", "###"],
    "L": ["..#", "###"],
}

# Hand-computed normalised shapes, rotation 0..3 (each is the previous one turned
# 90 degrees clockwise, (r, c) -> (c, H - 1 - r), then shifted to start at 0,0).
SHAPES = {
    "I": [
        ((0, 0), (0, 1), (0, 2), (0, 3)),  # ####
        ((0, 0), (1, 0), (2, 0), (3, 0)),  # vertical bar
        ((0, 0), (0, 1), (0, 2), (0, 3)),  # same as r0
        ((0, 0), (1, 0), (2, 0), (3, 0)),  # same as r1
    ],
    "O": [((0, 0), (0, 1), (1, 0), (1, 1))] * 4,
    "T": [
        ((0, 1), (1, 0), (1, 1), (1, 2)),  # .#. / ###
        ((0, 0), (1, 0), (1, 1), (2, 0)),  # #. / ## / #.   (spec example)
        ((0, 0), (0, 1), (0, 2), (1, 1)),  # ### / .#.
        ((0, 1), (1, 0), (1, 1), (2, 1)),  # .# / ## / .#
    ],
    "S": [
        ((0, 1), (0, 2), (1, 0), (1, 1)),  # .## / ##.
        ((0, 0), (1, 0), (1, 1), (2, 1)),  # #. / ## / .#
        ((0, 1), (0, 2), (1, 0), (1, 1)),  # same as r0
        ((0, 0), (1, 0), (1, 1), (2, 1)),  # same as r1
    ],
    "Z": [
        ((0, 0), (0, 1), (1, 1), (1, 2)),  # ##. / .##
        ((0, 1), (1, 0), (1, 1), (2, 0)),  # .# / ## / #.
        ((0, 0), (0, 1), (1, 1), (1, 2)),  # same as r0
        ((0, 1), (1, 0), (1, 1), (2, 0)),  # same as r1
    ],
    "J": [
        ((0, 0), (1, 0), (1, 1), (1, 2)),  # #.. / ###
        ((0, 0), (0, 1), (1, 0), (2, 0)),  # ## / #. / #.
        ((0, 0), (0, 1), (0, 2), (1, 2)),  # ### / ..#
        ((0, 1), (1, 1), (2, 0), (2, 1)),  # .# / .# / ##
    ],
    "L": [
        ((0, 2), (1, 0), (1, 1), (1, 2)),  # ..# / ###
        ((0, 0), (1, 0), (2, 0), (2, 1)),  # #. / #. / ##
        ((0, 0), (0, 1), (0, 2), (1, 0)),  # ### / #..
        ((0, 0), (0, 1), (1, 1), (2, 1)),  # ## / .# / .#
    ],
}

DISTINCT_SHAPES = {"O": 1, "I": 2, "S": 2, "Z": 2, "T": 4, "J": 4, "L": 4}

ALL_CASES = [(p, r) for p in "IOTSZJL" for r in range(4)]


def rotate_cw(cells):
    """Independent reference: 90 degrees clockwise, then normalise."""
    height = max(r for r, _ in cells) + 1
    turned = [(c, height - 1 - r) for r, c in cells]
    min_r = min(r for r, _ in turned)
    min_c = min(c for _, c in turned)
    return tuple(sorted((r - min_r, c - min_c) for r, c in turned))


def test_pieces_constant():
    assert PIECES == ("I", "O", "T", "S", "Z", "J", "L")


@pytest.mark.parametrize("piece,rotation", ALL_CASES)
def test_shape_matches_hand_computed_table(piece, rotation):
    assert piece_shape(piece, rotation) == SHAPES[piece][rotation]


@pytest.mark.parametrize("piece", PIECES)
def test_rotation_zero_matches_spawn_art(piece):
    expected = tuple(
        sorted(
            (r, c)
            for r, line in enumerate(SPAWN_ART[piece])
            for c, ch in enumerate(line)
            if ch == "#"
        )
    )
    assert piece_shape(piece, 0) == expected


def test_spec_example_t_rotation_1():
    assert piece_shape("T", 1) == ((0, 0), (1, 0), (1, 1), (2, 0))


@pytest.mark.parametrize("piece,rotation", ALL_CASES)
def test_shape_is_normalised_sorted_four_cells(piece, rotation):
    shape = piece_shape(piece, rotation)
    assert isinstance(shape, tuple)
    assert len(shape) == 4
    assert len(set(shape)) == 4
    assert all(isinstance(cell, tuple) and len(cell) == 2 for cell in shape)
    assert list(shape) == sorted(shape)
    assert min(r for r, _ in shape) == 0
    assert min(c for _, c in shape) == 0


@pytest.mark.parametrize("piece", PIECES)
@pytest.mark.parametrize("rotation", [1, 2, 3])
def test_each_rotation_is_previous_turned_clockwise(piece, rotation):
    assert piece_shape(piece, rotation) == rotate_cw(piece_shape(piece, rotation - 1))


@pytest.mark.parametrize("piece", PIECES)
def test_four_rotations_return_to_start(piece):
    cells = piece_shape(piece, 0)
    for _ in range(4):
        cells = rotate_cw(cells)
    assert cells == piece_shape(piece, 0)


@pytest.mark.parametrize("piece", PIECES)
def test_distinct_shape_count(piece):
    distinct = {piece_shape(piece, r) for r in range(4)}
    assert len(distinct) == DISTINCT_SHAPES[piece]


def test_distinct_shape_counts_sum():
    # O 1 + I/S/Z 2*3 + T/J/L 4*3 = 19 distinct (piece, shape) pairs.
    total = sum(len({piece_shape(p, r) for r in range(4)}) for p in PIECES)
    assert total == 19


@pytest.mark.parametrize(
    "piece,rotation,width",
    [
        ("I", 0, 4), ("I", 1, 1),
        ("O", 0, 2),
        ("T", 0, 3), ("T", 1, 2), ("T", 2, 3), ("T", 3, 2),
        ("S", 0, 3), ("S", 1, 2),
        ("Z", 0, 3), ("Z", 1, 2),
        ("J", 0, 3), ("J", 1, 2), ("J", 2, 3), ("J", 3, 2),
        ("L", 0, 3), ("L", 1, 2), ("L", 2, 3), ("L", 3, 2),
    ],
)
def test_shape_widths(piece, rotation, width):
    assert max(c for _, c in piece_shape(piece, rotation)) + 1 == width

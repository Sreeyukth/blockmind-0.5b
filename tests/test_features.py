"""board_features and get_metrics (docs/rules.md §9, §10)."""

import pytest

from blockmind.tetris import Placement, TetrisEnv, board_features

E = "." * 10


def board(*bottom_rows):
    rows = [E] * (20 - len(bottom_rows)) + list(bottom_rows)
    assert len(rows) == 20 and all(len(r) == 10 for r in rows)
    return rows


# Height of a column = 20 - (visible row index of its topmost '#').
# Holes = empty cells with a '#' somewhere above them in the same column.
# Bumpiness = sum of |h[c] - h[c+1]| over the 9 adjacent pairs.
CASES = [
    pytest.param(
        board(), [0] * 10, 0, 0, 0, 0,
        id="empty",
    ),
    pytest.param(
        board("##########"), [1] * 10, 10, 1, 0, 0,
        id="one_full_row",
    ),
    pytest.param(
        board(*["##########"] * 20), [20] * 10, 200, 20, 0, 0,
        id="all_filled",
    ),
    pytest.param(
        # Heights 0,1,2,3,4 then flat 0: bumpiness 1+1+1+1+4 = 8.
        board("....#.....", "...##.....", "..###.....", ".####....."),
        [0, 1, 2, 3, 4, 0, 0, 0, 0, 0], 10, 4, 0, 8,
        id="staircase",
    ),
    pytest.param(
        # col 0: top at row 17 -> h3, row 18 empty under it -> 1 hole.
        # col 1: top at row 16 -> h4, rows 17-19 empty -> 3 holes.
        # col 2: only row 19 -> h1, no hole. Bumpiness |3-4|+|4-1|+|1-0| = 5.
        board(".#........", "#.........", E, "#.#......."),
        [3, 4, 1, 0, 0, 0, 0, 0, 0, 0], 8, 4, 4, 5,
        id="holes_under_overhangs",
    ),
    pytest.param(
        # col 0 filled at rows 15, 17, 19: height 5, holes at rows 16 and 18.
        board("#.........", E, "#.........", E, "#........."),
        [5, 0, 0, 0, 0, 0, 0, 0, 0, 0], 5, 5, 2, 5,
        id="interleaved_holes_same_column",
    ),
    pytest.param(
        # Single cell in the top visible row: height 20, 19 holes below it,
        # bumpiness |0-20| + |20-0| = 40.
        [".....#...."] + [E] * 19,
        [0, 0, 0, 0, 0, 20, 0, 0, 0, 0], 20, 20, 19, 40,
        id="single_top_cell",
    ),
    pytest.param(
        # Tower in the last column: only the pair (8, 9) contributes, |0-20| = 20.
        [".........#"] * 20,
        [0] * 9 + [20], 20, 20, 0, 20,
        id="tower_last_column",
    ),
    pytest.param(
        # Alternating heights 1,0,1,0,...: nine adjacent pairs each differ by 1.
        board("#.#.#.#.#."),
        [1, 0] * 5, 5, 1, 0, 9,
        id="alternating",
    ),
    pytest.param(
        # A covered gap that is open on the side is still a hole only if '#' is
        # above it in the same column: col 1 is empty at rows 18-19 under row 17.
        board("###.......", "#.#.......", "#.#......."),
        [3, 3, 3, 0, 0, 0, 0, 0, 0, 0], 9, 3, 2, 3,
        id="cave",
    ),
]
# cave: rows 17 "###.......", 18 "#.#.......", 19 "#.#.......".
# heights: col0 top row 17 -> 3, col1 top row 17 -> 3, col2 -> 3. Holes: col 1 rows
# 18 and 19 -> 2. Bumpiness: |3-3|+|3-3|+|3-0| = 3.


@pytest.mark.parametrize("rows,heights,aggregate,max_h,holes,bumpiness", CASES)
def test_board_features(rows, heights, aggregate, max_h, holes, bumpiness):
    f = board_features(rows)
    assert isinstance(f["column_heights"], list)
    assert f["column_heights"] == heights
    assert f["aggregate_height"] == aggregate
    assert f["max_height"] == max_h
    assert f["holes"] == holes
    assert f["bumpiness"] == bumpiness


def test_board_features_keys():
    assert {
        "column_heights", "aggregate_height", "max_height", "holes", "bumpiness"
    } <= set(board_features(board()))


def test_board_features_accepts_tuple_and_does_not_mutate_input():
    rows = board(".#........", "#........." , E, "#.#.......")
    snapshot = list(rows)
    assert board_features(tuple(rows)) == board_features(rows)
    assert rows == snapshot


# ------------------------------------------------------------------------ get_metrics

METRIC_KEYS = {
    "score", "lines_cleared", "pieces_placed", "holes", "aggregate_height",
    "bumpiness", "max_height", "game_over", "truncated",
}


def test_metrics_keys_and_initial_values():
    env = TetrisEnv()
    env.reset(0)
    m = env.get_metrics()
    assert METRIC_KEYS <= set(m)
    assert (m["score"], m["lines_cleared"], m["pieces_placed"]) == (0, 0, 0)
    assert (m["holes"], m["aggregate_height"], m["bumpiness"], m["max_height"]) == (0, 0, 0, 0)
    assert m["game_over"] is False
    assert m["truncated"] is False


def test_metrics_features_follow_the_board():
    env = TetrisEnv()
    env.reset(0)
    env.set_board(board(".#........", "#.........", E, "#.#......."))
    m = env.get_metrics()
    assert (m["holes"], m["aggregate_height"], m["bumpiness"], m["max_height"]) == (4, 8, 5, 4)


def test_metrics_after_step_that_leaves_holes():
    # Col 0 is two high (rows 18-19). I r0 at col 0 rests on row 17 over cols 0-3.
    # Heights [3,3,3,3,0,...]: aggregate 12, max 3, bumpiness |3-0| = 3.
    # Holes: cols 1-3 each have rows 18-19 empty under row 17 -> 6.
    env = TetrisEnv()
    env.reset(0)
    env.set_pieces("I", "O")
    env.set_board(board("#.........", "#........."))
    env.step(Placement(0, 0))
    m = env.get_metrics()
    assert (m["holes"], m["aggregate_height"], m["max_height"], m["bumpiness"]) == (6, 12, 3, 3)
    assert (m["score"], m["lines_cleared"], m["pieces_placed"]) == (0, 0, 1)


def test_metrics_after_s_hangs_on_step():
    # Board after step (S r0 at col 0 over a block at (19,0)):
    #   row 17 ".##.......", row 18 "##........", row 19 "#.........".
    # Heights [2,3,3,0..]: aggregate 8, max 3, bumpiness 1+0+3 = 4.
    # Holes: col 1 row 19, col 2 rows 18-19 -> 3.
    env = TetrisEnv()
    env.reset(0)
    env.set_pieces("S", "O")
    env.set_board(board("#........."))
    env.step(Placement(0, 0))
    m = env.get_metrics()
    assert (m["holes"], m["aggregate_height"], m["max_height"], m["bumpiness"]) == (3, 8, 3, 4)


def test_metrics_features_computed_after_clearing():
    # Single clear: row 19 completes; the leftover "#........." falls to row 19.
    env = TetrisEnv()
    env.reset(0)
    env.set_pieces("I", "O")
    env.set_board(board("#.........", "######...."))
    env.step(Placement(0, 6))
    m = env.get_metrics()
    assert (m["score"], m["lines_cleared"], m["pieces_placed"]) == (100, 1, 1)
    assert (m["holes"], m["aggregate_height"], m["max_height"], m["bumpiness"]) == (0, 1, 1, 1)

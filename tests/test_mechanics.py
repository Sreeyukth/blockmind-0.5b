"""Drop/landing, collisions, line clears, scoring, top-out, truncation, errors
(docs/rules.md §3, §5, §6, §8, §10).

Coordinates: boards are given as 20 visible rows, top to bottom (visible row v is
full-grid row v + 4; hidden full-grid rows 0-3 are above visible row 0).
"""

import dataclasses

import pytest

from blockmind.tetris import (
    GameOverError,
    IllegalActionError,
    PIECES,
    Placement,
    TetrisEnv,
    piece_shape,
)

E = "." * 10


def board(*bottom_rows):
    """20 visible rows: empty at the top, `bottom_rows` at the bottom."""
    rows = [E] * (20 - len(bottom_rows)) + list(bottom_rows)
    assert len(rows) == 20 and all(len(r) == 10 for r in rows)
    return rows


EMPTY = board()


def make_env(piece="T", next_piece="I", rows=None, seed=0, **kwargs):
    env = TetrisEnv(**kwargs)
    env.reset(seed)
    env.set_pieces(piece, next_piece)
    if rows is not None:
        env.set_board(rows)
    return env


def filled_cells(rows):
    return {(r, c) for r, row in enumerate(rows) for c, ch in enumerate(row) if ch == "#"}


# ------------------------------------------------------------------ reset / structure


def test_reset_observation_is_empty_board():
    env = TetrisEnv()
    obs = env.reset(0)
    assert obs.board == tuple(EMPTY)
    assert (obs.pieces_placed, obs.score, obs.lines_cleared) == (0, 0, 0)
    assert obs.current_piece in PIECES and obs.next_piece in PIECES
    assert env.get_observation() == obs


def test_reset_discards_previous_episode():
    env = TetrisEnv()
    first = env.reset(3)
    env.step(Placement(0, 0))
    env.step(Placement(0, 0))
    assert env.reset(3) == first


def test_step_result_fields():
    env = make_env("O", "T")
    result = env.step(Placement(0, 4))
    assert result.lines_cleared == 0
    assert result.score_delta == 0
    assert result.terminated is False
    assert result.truncated is False
    assert isinstance(result.info, dict)
    assert result.observation == env.get_observation()


def test_step_promotes_next_piece_and_counts_pieces():
    env = make_env("T", "S")
    result = env.step(Placement(0, 0))
    obs = result.observation
    assert obs.current_piece == "S"
    assert obs.next_piece in PIECES
    assert obs.pieces_placed == 1


def test_observation_is_frozen():
    obs = TetrisEnv().reset(0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        obs.score = 5


# ------------------------------------------------------- drop and landing (no clears)


@pytest.mark.parametrize("piece", PIECES)
def test_empty_board_every_action_rests_on_the_floor(piece):
    # Lowest row of the shape lands on visible row 19; the shape's top row is
    # therefore at visible row 20 - height.
    for action in make_env(piece).get_legal_actions():
        env = make_env(piece)
        obs = env.step(action).observation
        shape = piece_shape(piece, action.rotation)
        height = max(r for r, _ in shape) + 1
        expected = {(20 - height + r, action.column + c) for r, c in shape}
        assert filled_cells(obs.board) == expected, action


@pytest.mark.parametrize(
    "piece,action,expected_bottom",
    [
        ("I", Placement(0, 0), ["####......"]),
        ("I", Placement(1, 9), [".........#"] * 4),
        ("O", Placement(0, 4), ["....##....", "....##...."]),
        # T r1 = (0,0),(1,0),(1,1),(2,0), height 3 -> rows 17..19, col 3..4
        ("T", Placement(1, 3), ["...#......", "...##.....", "...#......"]),
        # L r2 = ### / #.. -> rows 18..19
        ("L", Placement(2, 0), ["###.......", "#........."]),
        # J r3 = .# / .# / ## at col 8 -> cols 8..9, rows 17..19
        ("J", Placement(3, 8), [".........#", ".........#", "........##"]),
    ],
)
def test_empty_board_hand_checked_landings(piece, action, expected_bottom):
    env = make_env(piece)
    obs = env.step(action).observation
    assert obs.board == tuple(board(*expected_bottom))


LANDINGS = [
    pytest.param(
        # Rests on the filled cols 1-2 of row 19: O occupies rows 17-18.
        ["###......."], "O", Placement(0, 1),
        [".##.......", ".##.......", "###......."],
        id="flat_surface",
    ),
    pytest.param(
        # Col 0 is 2 high (rows 18-19); I (cols 0-3, one row) stops at row 17
        # and leaves cols 1-3 hollow beneath it.
        ["#.........", "#........."], "I", Placement(0, 0),
        ["####......", "#.........", "#........."],
        id="bridge_over_gap",
    ),
    pytest.param(
        # Overhang at visible row 16 (cols 0-2) with empty space below. Drop-only:
        # the I cannot tuck under it, it rests on row 15.
        ["###.......", E, E, E], "I", Placement(0, 0),
        ["####......", "###.......", E, E, E],
        id="no_tuck_under_overhang",
    ),
    pytest.param(
        # Ceiling at row 15 over cols 0-5. O at cols 5-6 is blocked by col 5 even
        # though col 6 is open below: rests on row 14 (occupies rows 13-14).
        ["######....", E, E, E, E], "O", Placement(0, 5),
        [".....##...", ".....##...", "######....", E, E, E, E],
        id="ceiling_blocks_o",
    ),
    pytest.param(
        # Vertical I beside an overhang passes by it and reaches the floor.
        ["###.......", E, E, E], "I", Placement(1, 3),
        ["####......", "...#......", "...#......", "...#......"],
        id="vertical_beside_overhang",
    ),
    pytest.param(
        # Z r0 = ##. / .##, col 0. Cells (R,0),(R,1),(R+1,1),(R+1,2); floor gives
        # R+1 = 19. Col 0's block is at row 19, below (18,0): no collision.
        ["#........."], "Z", Placement(0, 0),
        ["##........", "###......."],
        id="z_fits_step",
    ),
    pytest.param(
        # S r0 = .## / ##., col 0. Cells (R,1),(R,2),(R+1,0),(R+1,1). (19,0) is
        # filled so R+1 <= 18, R = 17.
        ["#........."], "S", Placement(0, 0),
        [".##.......", "##........", "#........."],
        id="s_hangs_on_step",
    ),
    pytest.param(
        # J r0 = #.. / ###, col 0. Cells (R,0),(R+1,0),(R+1,1),(R+1,2). (19,2) is
        # filled so R+1 <= 18, R = 17.
        ["..#......."], "J", Placement(0, 0),
        ["#.........", "###.......", "..#......."],
        id="j_on_uneven_floor",
    ),
]


@pytest.mark.parametrize("rows,piece,action,expected_bottom", LANDINGS)
def test_landing_positions(rows, piece, action, expected_bottom):
    env = make_env(piece, rows=board(*rows))
    result = env.step(action)
    assert result.observation.board == tuple(board(*expected_bottom))
    assert result.lines_cleared == 0
    assert result.score_delta == 0
    assert result.terminated is False


def test_second_piece_lands_on_first():
    env = make_env("O", "O")
    env.step(Placement(0, 0))
    obs = env.step(Placement(0, 0)).observation  # lands on top: rows 16-17
    assert obs.board == tuple(board(*["##........"] * 4))


def test_placing_does_not_mutate_other_cells():
    rows = board("#.#.#.#.#.", ".#.#.#.#.#")
    env = make_env("O", rows=rows)
    obs = env.step(Placement(0, 0)).observation
    # Col 0 is filled at row 18, so the O (cols 0-1) rests on it: rows 16-17.
    assert obs.board[18:] == tuple(rows[18:])
    assert filled_cells(obs.board) - filled_cells(rows) == {(16, 0), (16, 1), (17, 0), (17, 1)}


# ------------------------------------------------------------------------ line clears

CLEARS = [
    pytest.param(
        ["#.........", "######...."], "I", Placement(0, 6),
        1, 100, ["#........."],
        id="single",
    ),
    pytest.param(
        # O at cols 8-9 fills rows 18-19; the leftover row 17 falls two rows.
        ["#.#.......", "########..", "########.."], "O", Placement(0, 8),
        2, 300, ["#.#......."],
        id="double",
    ),
    pytest.param(
        # Vertical I in col 9 fills rows 16-19. Rows 17-19 complete; row 16 becomes
        # "#........#" and falls 3 rows.
        ["#.........", "#########.", "#########.", "#########."], "I", Placement(1, 9),
        3, 500, ["#........#"],
        id="triple",
    ),
    pytest.param(
        # Well in col 4, I fills rows 16-19; all four complete, row 15 falls 4 rows.
        ["..#.......", "####.#####", "####.#####", "####.#####", "####.#####"],
        "I", Placement(1, 4),
        4, 800, ["..#......."],
        id="tetris",
    ),
    pytest.param(
        # Rows 16-19 after the I: "#........#", full, "#######..#", full.
        # Rows 17 and 19 clear; 16 and 18 keep their order at the bottom.
        ["#.........", "#########.", "#######...", "#########."], "I", Placement(1, 9),
        2, 300, ["#........#", "#######..#"],
        id="non_adjacent",
    ),
]
CLEARS += [
    pytest.param(
        # I fills rows 16-19 of col 9. Row 16 "#########." -> full, row 19 full;
        # rows 17 "#######..#" and 18 "#.#......#" survive in order.
        ["#########.", "#######...", "#.#.......", "#########."], "I", Placement(1, 9),
        2, 300, ["#######..#", "#.#......#"],
        id="non_adjacent_with_gap_rows",
    ),
]


@pytest.mark.parametrize("rows,piece,action,lines,points,expected_bottom", CLEARS)
def test_line_clears_and_points(rows, piece, action, lines, points, expected_bottom):
    env = make_env(piece, rows=board(*rows))
    result = env.step(action)
    assert result.lines_cleared == lines
    assert result.score_delta == points
    assert result.terminated is False
    obs = result.observation
    assert obs.board == tuple(board(*expected_bottom))
    assert obs.lines_cleared == lines
    assert obs.score == points
    assert obs.pieces_placed == 1


def test_score_and_lines_accumulate_and_survive_set_board():
    env = make_env("I", "I", rows=board("######...."))
    r1 = env.step(Placement(0, 6))  # single: +100
    assert (r1.score_delta, r1.observation.score) == (100, 100)

    env.set_board(board(*["#########."] * 3))
    env.set_pieces("I", "T")
    metrics = env.get_metrics()
    assert (metrics["score"], metrics["lines_cleared"], metrics["pieces_placed"]) == (100, 1, 1)

    r2 = env.step(Placement(1, 9))  # I fills rows 16-19 col 9: rows 17-19 clear, +500
    assert r2.lines_cleared == 3 and r2.score_delta == 500
    obs = r2.observation
    assert (obs.score, obs.lines_cleared, obs.pieces_placed) == (600, 4, 2)
    assert obs.board == tuple(board(".........#"))  # leftover top cell of the I


def test_set_pieces_and_set_board_do_not_change_metrics():
    env = make_env("O", "O")
    env.step(Placement(0, 0))
    before = env.get_metrics()
    env.set_board(EMPTY)
    env.set_pieces("T", "I")
    after = env.get_metrics()
    for key in ("score", "lines_cleared", "pieces_placed", "game_over", "truncated"):
        assert after[key] == before[key]


def test_set_pieces_sets_current_and_next():
    env = make_env("I", "I")
    env.set_pieces("L", "Z")
    obs = env.get_observation()
    assert (obs.current_piece, obs.next_piece) == ("L", "Z")
    assert len(obs.legal_actions) == 34


# --------------------------------------------------------------------------- top-out

# Column 0 filled from visible row `top` to the floor; O at cols 0-1 rests on it.
# Column 0 top at visible row 2 (full row 6): O bottom at full row 5, so the O fills
# full rows 4-5 = visible rows 0-1 -> nothing in the hidden rows.
# Column 0 top at visible row 1 (full row 5): O fills full rows 3-4 -> row 3 hidden.
COL0_HEIGHT_18 = [E, E] + ["#........."] * 18
COL0_HEIGHT_19 = [E] + ["#........."] * 19


def test_piece_ending_just_below_hidden_rows_is_not_top_out():
    env = make_env("O", "I", rows=COL0_HEIGHT_18)
    result = env.step(Placement(0, 0))
    assert result.terminated is False
    assert result.observation.board[:2] == ("##........", "##........")
    assert env.get_metrics()["game_over"] is False


def test_piece_reaching_hidden_row_is_top_out():
    env = make_env("O", "I", rows=COL0_HEIGHT_19)
    result = env.step(Placement(0, 0))
    assert result.terminated is True
    assert result.truncated is False
    # O fills full rows 3-4; only row 4 (visible row 0) is shown.
    assert result.observation.board[0] == "##........"
    assert env.get_metrics()["game_over"] is True


def test_terminating_placement_is_counted():
    env = make_env("O", "I", rows=COL0_HEIGHT_19)
    result = env.step(Placement(0, 0))
    obs = result.observation
    assert obs.pieces_placed == 1
    assert env.get_metrics()["pieces_placed"] == 1


# Vertical I in col 9, "########." style tests.
#   visible row 2: cols 0-8 filled (or 0-7), visible row 3: only col 9 filled.
# The I falls until (full row 7 = visible 3, col 9) blocks it: it occupies full rows
# 3-6, i.e. one hidden row (3) plus visible rows 0-2.
TOPOUT_I_FULL_ROW = [E, E, "#########.", ".........#"] + [E] * 16
TOPOUT_I_GAP_ROW = [E, E, "########..", ".........#"] + [E] * 16


def test_clear_that_brings_piece_back_down_is_not_top_out():
    # Visible row 2 is completed by the I and cleared; the I cells above it
    # (full rows 3-5) shift down to full rows 4-6 = visible rows 0-2. Hidden empty.
    env = make_env("I", "T", rows=TOPOUT_I_FULL_ROW)
    result = env.step(Placement(1, 9))
    assert result.lines_cleared == 1
    assert result.score_delta == 100
    assert result.terminated is False
    assert result.observation.board == tuple([".........#"] * 4 + [E] * 16)


def test_same_placement_without_clear_is_top_out():
    # Row 2 is missing col 8, so nothing clears and the I keeps full row 3 (hidden).
    env = make_env("I", "T", rows=TOPOUT_I_GAP_ROW)
    result = env.step(Placement(1, 9))
    assert result.lines_cleared == 0
    assert result.score_delta == 0
    assert result.terminated is True
    assert result.observation.pieces_placed == 1


def test_top_out_with_a_clear_still_counts_points_and_lines():
    # L r1 = #. / #. / ##, col 8. Visible row 0 is "########.." and (1,9) is filled,
    # so the L stops with cells at full rows 2,3,4 (col 8) and 4 (col 9). Full row 4
    # (= visible row 0) completes and clears; the two upper cells fall to full rows
    # 3 and 4, so row 3 is still occupied: top-out despite the clear.
    rows = ["########..", ".........#"] + [E] * 18
    env = make_env("L", "I", rows=rows)
    result = env.step(Placement(1, 8))
    assert result.lines_cleared == 1
    assert result.score_delta == 100
    assert result.terminated is True
    obs = result.observation
    assert (obs.score, obs.lines_cleared, obs.pieces_placed) == (100, 1, 1)
    assert obs.board[:2] == ("........#.", ".........#")


# ------------------------------------------------------- after the episode is over


def topped_out_env(**kwargs):
    env = make_env("O", "I", rows=COL0_HEIGHT_19, **kwargs)
    assert env.step(Placement(0, 0)).terminated
    return env


def test_step_after_termination_raises_game_over():
    env = topped_out_env()
    with pytest.raises(GameOverError):
        env.step(Placement(0, 0))
    with pytest.raises(GameOverError):
        env.step(Placement(1, 0))  # whatever the action, the episode is over


def test_legal_actions_empty_after_termination_but_pieces_still_drawn():
    env = topped_out_env()
    assert env.get_legal_actions() == []
    obs = env.get_observation()
    assert obs.legal_actions == ()
    assert obs.current_piece == "I"  # the previous next piece
    assert obs.next_piece in PIECES


def test_terminating_step_result_has_empty_legal_actions():
    env = make_env("O", "I", rows=COL0_HEIGHT_19)
    result = env.step(Placement(0, 0))
    assert result.observation.legal_actions == ()
    assert result.observation.current_piece == "I"


def test_reset_after_game_over_starts_fresh():
    env = topped_out_env()
    obs = env.reset(0)
    assert obs.pieces_placed == 0 and obs.board == tuple(EMPTY)
    assert len(obs.legal_actions) > 0
    env.step(Placement(0, 0))  # does not raise


# ---------------------------------------------------------------- truncation (§8)


@pytest.mark.parametrize("max_pieces", [1, 3, 5])
def test_truncation_at_max_pieces(max_pieces):
    env = TetrisEnv(max_pieces=max_pieces)
    env.reset(0)
    for i in range(1, max_pieces + 1):
        env.set_board(EMPTY)  # keep the stack from topping out
        result = env.step(Placement(0, 0))
        assert result.truncated is (i == max_pieces)
        assert result.terminated is False
        assert result.observation.pieces_placed == i
    metrics = env.get_metrics()
    assert metrics["truncated"] is True and metrics["game_over"] is False


def test_step_after_truncation_raises_game_over():
    env = TetrisEnv(max_pieces=2)
    env.reset(0)
    env.step(Placement(0, 0))
    env.set_board(EMPTY)
    assert env.step(Placement(0, 0)).truncated
    with pytest.raises(GameOverError):
        env.step(Placement(0, 0))


def test_legal_actions_empty_after_truncation_but_pieces_still_drawn():
    env = TetrisEnv(max_pieces=1)
    env.reset(0)
    env.set_pieces("T", "S")
    result = env.step(Placement(0, 0))
    assert result.truncated is True
    assert result.observation.legal_actions == ()
    assert env.get_legal_actions() == []
    obs = env.get_observation()
    assert obs.legal_actions == ()
    assert obs.current_piece == "S"
    assert obs.next_piece in PIECES


def test_no_truncation_without_max_pieces():
    env = TetrisEnv()
    env.reset(0)
    for _ in range(40):
        env.set_board(EMPTY)
        result = env.step(Placement(0, 0))
        assert result.truncated is False
    assert env.get_metrics()["truncated"] is False


def test_top_out_on_the_max_pieces_step_is_terminated_not_truncated():
    env = make_env("O", "I", rows=COL0_HEIGHT_19, max_pieces=1)
    result = env.step(Placement(0, 0))
    assert result.terminated is True
    assert result.truncated is False
    metrics = env.get_metrics()
    assert metrics["game_over"] is True
    assert metrics["truncated"] is False
    with pytest.raises(GameOverError):
        env.step(Placement(0, 0))


def test_top_out_before_max_pieces_is_terminated_not_truncated():
    env = make_env("O", "I", rows=COL0_HEIGHT_19, max_pieces=5)
    result = env.step(Placement(0, 0))
    assert (result.terminated, result.truncated) == (True, False)


def test_reset_clears_truncation():
    env = TetrisEnv(max_pieces=1)
    env.reset(0)
    env.step(Placement(0, 0))
    obs = env.reset(0)
    assert obs.pieces_placed == 0
    assert env.get_metrics()["truncated"] is False
    assert env.step(Placement(0, 0)).truncated is True


# ------------------------------------------------------------------ before reset


@pytest.mark.parametrize(
    "call",
    [
        lambda env: env.step(Placement(0, 0)),
        lambda env: env.get_observation(),
        lambda env: env.get_legal_actions(),
    ],
    ids=["step", "get_observation", "get_legal_actions"],
)
def test_runtime_error_before_reset(call):
    env = TetrisEnv()
    with pytest.raises(RuntimeError):
        call(env)


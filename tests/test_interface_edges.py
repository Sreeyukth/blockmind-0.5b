"""Interface edge cases from docs/rules.md §10 (added after the M1 spec review)."""

import pytest

from blockmind.tetris import Placement, TetrisEnv


@pytest.mark.parametrize(
    "call",
    [
        lambda e: e.get_metrics(),
        lambda e: e.set_board(["." * 10] * 20),
        lambda e: e.set_pieces("T", "I"),
    ],
)
def test_more_methods_require_reset(call):
    with pytest.raises(RuntimeError):
        call(TetrisEnv())


@pytest.mark.parametrize(
    "rows",
    [
        ["." * 10] * 19,               # too few rows
        ["." * 10] * 21,               # too many rows
        ["." * 9] + ["." * 10] * 19,   # short row
        ["x" * 10] + ["." * 10] * 19,  # bad character
    ],
)
def test_set_board_rejects_malformed_rows(rows):
    env = TetrisEnv()
    env.reset(0)
    with pytest.raises(ValueError):
        env.set_board(rows)


def test_set_pieces_rejects_unknown_piece():
    env = TetrisEnv()
    env.reset(0)
    with pytest.raises(ValueError):
        env.set_pieces("X", "I")


def test_set_board_clears_hidden_rows():
    # Fill the visible board to row 1 so a vertical I lands partly in the hidden rows
    # and tops out; then set_board an empty board: the next placement must not top out.
    env = TetrisEnv()
    env.reset(0)
    env.set_board(["." * 10] + ["#........." ] + ["#........."] * 18)
    env.set_pieces("I", "O")
    assert env.step(Placement(1, 0)).terminated
    env.reset(0)
    env.set_board(["#........."] * 20)
    env.set_pieces("O", "O")
    env.set_board(["." * 10] * 20)
    result = env.step(Placement(0, 0))
    assert not result.terminated
    assert result.observation.board[-2:] == ("##........", "##........")


def test_wrong_action_type_is_illegal_not_crash():
    env = TetrisEnv()
    env.reset(0)
    from blockmind.tetris import IllegalActionError

    with pytest.raises(IllegalActionError):
        env.step((0, 0))

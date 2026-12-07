"""render_observation text format (docs/rules.md §12)."""

import re

import pytest

from blockmind.tetris import PIECES, Placement, TetrisEnv, render_observation

E = "." * 10
COUNTS = {"O": 9, "I": 17, "S": 17, "Z": 17, "T": 34, "J": 34, "L": 34}

# Distinctive rows so a misplaced or reversed board is caught.
BOARD_ROWS = [E] * 16 + ["...#......", "..###.....", "#.#####..#", "#########."]
ACTION_RE = re.compile(r"^(\d+): rotation=(\d+), column=(\d+)$", re.MULTILINE)


def observe(piece="T", next_piece="I", rows=BOARD_ROWS):
    env = TetrisEnv()
    env.reset(0)
    env.set_pieces(piece, next_piece)
    env.set_board(rows)
    return env, env.get_observation()


def test_board_rows_present_in_order_after_board_header():
    _, obs = observe()
    lines = render_observation(obs).splitlines()
    start = lines.index("BOARD:")
    assert lines[start + 1:start + 21] == list(BOARD_ROWS)
    assert tuple(lines[start + 1:start + 21]) == obs.board


def test_current_and_next_piece_lines():
    _, obs = observe("T", "I")
    lines = render_observation(obs).splitlines()
    assert "CURRENT_PIECE: T" in lines
    assert "NEXT_PIECE: I" in lines
    assert lines.index("CURRENT_PIECE: T") < lines.index("NEXT_PIECE: I")


@pytest.mark.parametrize("piece", PIECES)
def test_action_ids_are_one_based_and_follow_legal_action_order(piece):
    env, obs = observe(piece, "L")
    text = render_observation(obs)
    found = [(int(i), int(r), int(c)) for i, r, c in ACTION_RE.findall(text)]
    expected = [(i + 1, a.rotation, a.column) for i, a in enumerate(env.get_legal_actions())]
    assert found == expected
    assert len(found) == COUNTS[piece]
    assert found[0][0] == 1


def test_removed_duplicates_do_not_appear_as_actions():
    _, obs = observe("O", "I")
    rotations = {int(r) for _, r, _ in ACTION_RE.findall(render_observation(obs))}
    assert rotations == {0}


def test_first_action_line_text():
    _, obs = observe("T", "I")
    lines = render_observation(obs).splitlines()
    start = lines.index("LEGAL_ACTIONS:")
    assert lines[start + 1] == "1: rotation=0, column=0"
    assert lines[start + 2] == "2: rotation=0, column=1"


def test_closing_instruction_is_last_line():
    _, obs = observe()
    last = render_observation(obs).rstrip().splitlines()[-1]
    assert last == "Choose exactly one legal action ID."


def test_sections_in_spec_order():
    _, obs = observe()
    lines = render_observation(obs).splitlines()
    order = [
        lines.index("BOARD:"),
        lines.index("CURRENT_PIECE: T"),
        lines.index("NEXT_PIECE: I"),
        lines.index("LEGAL_ACTIONS:"),
        lines.index("Choose exactly one legal action ID."),
    ]
    assert order == sorted(order)


def test_header_lines():
    _, obs = observe()
    lines = render_observation(obs).splitlines()
    assert lines[0] == "GAME: TETRIS"
    assert "BOARD_WIDTH: 10" in lines
    assert "BOARD_HEIGHT: 20" in lines


def test_render_is_pure_and_tracks_the_observation():
    env, obs = observe("O", "I")
    text = render_observation(obs)
    assert render_observation(obs) == text
    after = env.step(Placement(0, 0)).observation
    new_text = render_observation(after)
    assert new_text != text
    assert "CURRENT_PIECE: I" in new_text.splitlines()
    assert len(ACTION_RE.findall(new_text)) == 17

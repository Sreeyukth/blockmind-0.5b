"""Score-seeking teacher (D-024): values against an independent reference, and the intended behaviour."""

import math

import pytest

from blockmind.agents.score_agent import ScoreAgent, ScoreWeights
from blockmind.tetris import TetrisEnv, board_features, simulate
from blockmind.tetris.simulate import full_masks

W = ScoreWeights()


def _obs(board, current, next_piece):
    env = TetrisEnv()
    env.reset(0)
    env.set_board(list(board))
    env.set_pieces(current, next_piece)
    return env.get_observation()


def _clear(lines, w):
    return w.tetris if lines == 4 else w.small_clear * lines


def _board_value(board, w):
    """Reference built from the board strings, not from row masks."""
    f = board_features(board)
    h = f["column_heights"]
    others = [c for c in range(10) if c != w.well_column]
    bump = sum(abs(h[a] - h[b]) for a, b in zip(others, others[1:]))
    ready = sum(1 for row in board if all(row[c] == "#" for c in others) and row[w.well_column] == ".")
    excess = max(0.0, f["max_height"] - w.safe_height)
    return (
        -w.holes * f["holes"]
        - w.bumpiness * bump
        - w.aggregate_height * sum(h[c] for c in others)
        - w.well_blocked * h[w.well_column]
        + w.ready_rows * min(ready, 4)
        - w.danger * excess**2
    )


def _reference_2ply(obs, w):
    out = []
    for a in obs.legal_actions:
        s1 = simulate(obs.board, obs.current_piece, a)
        if s1.topped_out:
            out.append(-math.inf)
            continue
        best = -math.inf
        for b in _obs(s1.board, obs.next_piece, "I").legal_actions:
            s2 = simulate(s1.board, obs.next_piece, b)
            if not s2.topped_out:
                best = max(best, _clear(s1.lines_cleared, w) + _clear(s2.lines_cleared, w) + _board_value(s2.board, w))
        out.append(best)
    return out


READY4 = ["." * 10] * 15 + ["####......"] + ["#" * 9 + "."] * 4


@pytest.mark.parametrize("current,next_piece", [("I", "O"), ("T", "I"), ("L", "S")])
def test_two_ply_scores_match_reference(current, next_piece):
    obs = _obs(READY4, current, next_piece)
    got = ScoreAgent(W).scores(obs)
    assert got == pytest.approx(_reference_2ply(obs, W))


def test_one_ply_scores_match_reference():
    obs = _obs(READY4, "I", "O")
    got = ScoreAgent(W, lookahead=False).scores(obs)
    want = []
    for a in obs.legal_actions:
        s = simulate(obs.board, "I", a)
        want.append(-math.inf if s.topped_out else _clear(s.lines_cleared, W) + _board_value(s.board, W))
    assert got == pytest.approx(want)


def test_takes_the_four_line_clear():
    obs = _obs(READY4, "I", "O")
    a = ScoreAgent(W).act(obs)
    assert simulate(obs.board, "I", a).lines_cleared == 4


def test_keeps_the_well_open_for_other_pieces():
    obs = _obs(READY4, "O", "T")
    a = ScoreAgent(W).act(obs)
    assert a.column + 1 < W.well_column  # an O placed anywhere right of column 7 covers the well


def test_well_column_is_configurable():
    w = ScoreWeights(well_column=0)
    board = ["." * 10] * 16 + ["." + "#" * 9] * 4
    obs = _obs(board, "I", "O")
    a = ScoreAgent(w).act(obs)
    assert simulate(obs.board, "I", a).lines_cleared == 4
    # column 0 is a ready well for w; for the default agent column 9 is filled (well blocked, no ready rows)
    masks = full_masks(board)
    assert ScoreAgent(w).board_value(masks) == pytest.approx(_board_value(board, w))
    assert ScoreAgent(w).board_value(masks) > ScoreAgent(W).board_value(masks)


def test_deterministic():
    env = TetrisEnv(max_pieces=60)
    obs = env.reset(100000)
    agent = ScoreAgent(W)
    first = []
    while True:
        a = agent.act(obs)
        first.append(a)
        r = env.step(a)
        obs = r.observation
        if r.terminated or r.truncated:
            break
    env2 = TetrisEnv(max_pieces=60)
    obs = env2.reset(100000)
    for a in first:
        assert ScoreAgent(W).act(obs) == a
        obs = env2.step(a).observation

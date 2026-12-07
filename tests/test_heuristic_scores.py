"""2-ply heuristic values against an independent reference built from simulate() (evaluation_protocol §2).

Added after a mutation check: dropping the first placement's lines from the 2-ply sum
did not change any chosen action in the original suite, so compare the values directly.
"""

import math

import pytest

from blockmind.agents import DEFAULT_WEIGHTS, HeuristicAgent
from blockmind.tetris import TetrisEnv, board_features, simulate


def _legal(board, piece):
    env = TetrisEnv()
    env.reset(0)
    env.set_board(list(board))
    env.set_pieces(piece, "I")
    return env.get_legal_actions()


def _value(board, lines, w):
    f = board_features(board)
    return w.lines * lines - w.holes * f["holes"] - w.aggregate_height * f["aggregate_height"] - w.bumpiness * f["bumpiness"]


def _reference_2ply(obs, w):
    out = []
    for a in obs.legal_actions:
        s1 = simulate(obs.board, obs.current_piece, a)
        if s1.topped_out:
            out.append(-math.inf)
            continue
        best = -math.inf
        for b in _legal(s1.board, obs.next_piece):
            s2 = simulate(s1.board, obs.next_piece, b)
            if not s2.topped_out:
                best = max(best, _value(s2.board, s1.lines_cleared + s2.lines_cleared, w))
        out.append(best)
    return out


@pytest.mark.parametrize("current,next_piece", [("I", "O"), ("I", "T"), ("L", "I")])
def test_two_ply_scores_include_first_placement_lines(current, next_piece):
    # Rows 18-19 are full except column 9, so a vertical I there clears 2 lines on the first ply.
    board = ["." * 10] * 16 + ["#" * 4 + "." * 6, "#" * 8 + "..", "#" * 9 + ".", "#" * 9 + "."]
    env = TetrisEnv()
    env.reset(0)
    env.set_board(board)
    env.set_pieces(current, next_piece)
    obs = env.get_observation()
    got = HeuristicAgent(DEFAULT_WEIGHTS, lookahead=True).scores(obs)
    assert got == pytest.approx(_reference_2ply(obs, DEFAULT_WEIGHTS))
    if current == "I":
        first_ply_lines = [simulate(obs.board, current, a).lines_cleared for a in obs.legal_actions]
        assert max(first_ply_lines) == 2  # the scenario really exercises a first-ply clear


def test_one_ply_scores_match_formula():
    board = ["." * 10] * 18 + ["#" * 9 + ".", "#" * 9 + "."]
    env = TetrisEnv()
    env.reset(0)
    env.set_board(board)
    env.set_pieces("I", "O")
    obs = env.get_observation()
    got = HeuristicAgent(DEFAULT_WEIGHTS).scores(obs)
    want = []
    for a in obs.legal_actions:
        s = simulate(obs.board, "I", a)
        want.append(-math.inf if s.topped_out else _value(s.board, s.lines_cleared, DEFAULT_WEIGHTS))
    assert got == pytest.approx(want)


def test_evaluate_rejects_empty_seeds():
    from blockmind.agents import RandomAgent
    from blockmind.evaluation import evaluate

    with pytest.raises(ValueError):
        evaluate(RandomAgent, [], max_pieces=10)

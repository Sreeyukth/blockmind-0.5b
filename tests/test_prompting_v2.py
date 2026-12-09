"""prompt-v2 (decisions.md D-018): per-action outcome features."""

import math

import pytest

from blockmind.agents import HeuristicAgent
from blockmind.prompting import PROMPT_VERSIONS, action_outcomes, build_messages, format_prompt
from blockmind.tetris import TetrisEnv


def _observations(n_games=4, steps=25):
    agent = HeuristicAgent()
    for seed in range(n_games):
        env = TetrisEnv()
        obs = env.reset(seed)
        for _ in range(steps):
            yield obs
            res = env.step(agent.act(obs))
            if res.terminated or res.truncated:
                break
            obs = res.observation


def test_v1_is_default_and_unchanged():
    obs = next(_observations())
    assert format_prompt(obs) == format_prompt(obs, "prompt-v1")
    assert "COLUMN_HEIGHTS" not in format_prompt(obs) and "holes=" not in format_prompt(obs)
    assert build_messages(obs) == build_messages(obs, version="prompt-v1")


def test_unknown_version_rejected():
    with pytest.raises(ValueError):
        format_prompt(next(_observations()), "prompt-v9")
    assert PROMPT_VERSIONS == ("prompt-v1", "prompt-v2")


def test_outcomes_match_env_step_and_heuristic_value():
    """Each action's outcome equals what the environment does, and reproduces the 1-ply score."""
    agent = HeuristicAgent()
    w = agent.weights
    for obs in _observations(n_games=2, steps=15):
        outs = action_outcomes(obs)
        assert len(outs) == len(obs.legal_actions)
        for o, s in zip(outs, agent.scores(obs)):
            v = -math.inf if o["top_out"] else (w.lines * o["lines"] - w.holes * o["holes"]
                                                - w.aggregate_height * o["agg_height"] - w.bumpiness * o["bumpiness"])
            assert v == pytest.approx(s) if s != -math.inf else v == -math.inf


def test_v2_lists_every_action_in_order_with_outcomes():
    for obs in _observations(n_games=1, steps=10):
        text = format_prompt(obs, "prompt-v2")
        lines = text.splitlines()
        assert f"CURRENT_PIECE: {obs.current_piece}" in lines and f"NEXT_PIECE: {obs.next_piece}" in lines
        assert any(l.startswith("COLUMN_HEIGHTS: ") for l in lines) and any(l.startswith("HOLES: ") for l in lines)
        acts = [l for l in lines if l[:1].isdigit() and ": rot=" in l]
        assert len(acts) == len(obs.legal_actions)
        for i, (line, a, o) in enumerate(zip(acts, obs.legal_actions, action_outcomes(obs)), start=1):
            assert line.startswith(f"{i}: rot={a.rotation} col={a.column} lines={o['lines']} holes={o['holes']} ")
        # the board block is identical to v1's
        v1 = format_prompt(obs, "prompt-v1").splitlines()
        assert v1[:26] == lines[:26]

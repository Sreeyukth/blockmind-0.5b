"""Demonstration generator with the score teacher and a separate behaviour policy (D-025)."""

import json

from blockmind.agents import HeuristicAgent, HeuristicWeights
from blockmind.agents.score_agent import ScoreAgent, ScoreWeights
from blockmind.data.generate import DEFAULT_TUNING, play_seed, teacher_argmax
from blockmind.data.schema import record_to_observation

SCORE_CFG = {"name": "score-2ply-tuned", "weights": json.loads(DEFAULT_TUNING["score2ply"].read_text())["selected_weights"], "lookahead": True}
LINES_CFG = {"name": "heuristic-2ply-tuned", "weights": json.loads(DEFAULT_TUNING["2ply"].read_text())["selected_weights"], "lookahead": True}


def test_labels_are_score_teacher_choices():
    recs = play_seed(SCORE_CFG, "train", 25, 0.0, 1_100_000)
    agent = ScoreAgent(ScoreWeights(**SCORE_CFG["weights"]))
    for r in recs:
        obs = record_to_observation(r)
        assert obs.legal_actions[r["teacher_action_index"]] == agent.act(obs)
        assert r["teacher_action_index"] == teacher_argmax(r["teacher_scores"])
        assert r["teacher"]["name"] == "score-2ply-tuned" and "behaviour" not in r["teacher"]


def test_behaviour_policy_drives_but_does_not_label():
    recs = play_seed(SCORE_CFG, "train", 40, 0.0, 1_100_001, behaviour_cfg=LINES_CFG)
    lines = HeuristicAgent(HeuristicWeights(**LINES_CFG["weights"]), lookahead=True)
    score = ScoreAgent(ScoreWeights(**SCORE_CFG["weights"]))
    differs = 0
    for a, b in zip(recs, recs[1:]):
        obs = record_to_observation(a)
        moved = lines.act(obs)  # the executed move is the lines teacher's
        assert b["step"] == a["step"] + 1
        assert obs.legal_actions[a["teacher_action_index"]] == score.act(obs)
        differs += moved != score.act(obs)
        assert a["teacher"]["behaviour"] == "heuristic-2ply-tuned"
    assert differs > 0  # the two policies really disagree somewhere, so the test can tell them apart
    # the trajectory follows the behaviour policy: replay it with the lines teacher and compare boards
    from blockmind.tetris import TetrisEnv
    env = TetrisEnv(max_pieces=40)
    obs = env.reset(1_100_001)
    for r in recs:
        assert list(obs.board) == r["board"]
        obs = env.step(lines.act(obs)).observation

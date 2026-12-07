"""M2 evaluation runner (docs/evaluation_protocol.md section 3).

Fake agents and factories live at module top level so that worker processes
can unpickle them.
"""

import dataclasses
import functools
import json
import math
import statistics

import pytest

from blockmind.agents import HeuristicAgent, RandomAgent
from blockmind.evaluation import EvalReport, GameRecord, evaluate
from blockmind.tetris import Placement, TetrisEnv

GAME_FIELDS = (
    "seed",
    "pieces_placed",
    "lines_cleared",
    "score",
    "game_over",
    "invalid_action",
    "final_holes",
    "final_aggregate_height",
    "final_bumpiness",
    "final_max_height",
    "actions",
)
METRICS = ("pieces_placed", "lines_cleared", "score")
STAT_KEYS = ("mean", "std", "ci95", "min", "median", "max")


# --------------------------------------------------------------------------
# Fake agents (module level => picklable)
# --------------------------------------------------------------------------


class FirstLegalAgent:
    """Always the first legal action.  Cannot top out within ~10 pieces."""

    name = "first_legal"

    def reset(self, seed):
        pass

    def act(self, obs):
        return obs.legal_actions[0]


class BadAfterKAgent:
    """First-legal for ``k`` acts, then an out-of-bounds placement."""

    name = "bad_after_k"

    def __init__(self, k=2):
        self.k = k
        self.calls = 0

    def reset(self, seed):
        self.calls = 0

    def act(self, obs):
        self.calls += 1
        if self.calls > self.k:
            return Placement(0, 10)  # never in bounds
        return obs.legal_actions[0]


class RaisingAfterKAgent:
    """First-legal for ``k`` acts, then raises."""

    name = "raising_after_k"

    def __init__(self, k=2):
        self.k = k
        self.calls = 0

    def reset(self, seed):
        self.calls = 0

    def act(self, obs):
        self.calls += 1
        if self.calls > self.k:
            raise RuntimeError("boom")
        return obs.legal_actions[0]


class NoneAgent:
    name = "none_agent"

    def reset(self, seed):
        pass

    def act(self, obs):
        return None


class DuplicateOAgent:
    """Plays first-legal, but returns the removed duplicate (1, 0) for an O."""

    name = "duplicate_o"

    def reset(self, seed):
        pass

    def act(self, obs):
        if obs.current_piece == "O":
            return Placement(1, 0)
        return obs.legal_actions[0]


class BadOnOddSeedAgent:
    """Bad (illegal action on act number ``k + 1``) only when the seed is odd."""

    name = "bad_on_odd_seed"

    def __init__(self, k=2):
        self.k = k
        self.bad = False
        self.calls = 0

    def reset(self, seed):
        self.bad = seed % 2 == 1
        self.calls = 0

    def act(self, obs):
        self.calls += 1
        if self.bad and self.calls > self.k:
            return Placement(0, 10)
        return obs.legal_actions[0]


class RecordingAgent:
    """First-legal agent that logs everything it is shown (workers=1 only)."""

    name = "recording"
    log = []

    def reset(self, seed):
        RecordingAgent.log.append(("reset", seed))

    def act(self, obs):
        RecordingAgent.log.append(
            ("act", obs.pieces_placed, obs.current_piece, obs.next_piece, len(obs.legal_actions))
        )
        return obs.legal_actions[0]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def replay(rec, max_pieces, n_actions=None):
    """Replay a record's actions in a fresh env; return the env."""
    env = TetrisEnv(max_pieces=max_pieces)
    env.reset(rec.seed)
    actions = rec.actions if n_actions is None else rec.actions[:n_actions]
    for rotation, column in actions:
        env.step(Placement(rotation, column))
    return env


def assert_record_matches_env(rec, env):
    m = env.get_metrics()
    assert rec.pieces_placed == m["pieces_placed"]
    assert rec.lines_cleared == m["lines_cleared"]
    assert rec.score == m["score"]
    assert rec.final_holes == m["holes"]
    assert rec.final_aggregate_height == m["aggregate_height"]
    assert rec.final_bumpiness == m["bumpiness"]
    assert rec.final_max_height == m["max_height"]


# --------------------------------------------------------------------------
# Structure, ordering, horizon
# --------------------------------------------------------------------------


def test_report_structure_and_record_fields():
    report = evaluate(FirstLegalAgent, [0, 1, 2], max_pieces=6)
    assert isinstance(report, EvalReport)
    assert isinstance(report.games, list)
    assert isinstance(report.summary, dict)
    assert len(report.games) == 3
    for rec in report.games:
        assert isinstance(rec, GameRecord)
        for field in GAME_FIELDS:
            assert hasattr(rec, field), field
        assert isinstance(rec.actions, list)
        assert all(len(a) == 2 for a in rec.actions)


def test_games_are_in_seed_order():
    seeds = list(range(40, 46))
    report = evaluate(FirstLegalAgent, seeds, max_pieces=5)
    assert [g.seed for g in report.games] == seeds


def test_games_follow_the_order_of_the_seeds_iterable():
    """Interpretation of 'seed order': the order in which seeds were given."""
    seeds = [50, 7, 31, 2]
    report = evaluate(FirstLegalAgent, seeds, max_pieces=5)
    assert [g.seed for g in report.games] == seeds


def test_seeds_may_be_any_iterable():
    report = evaluate(FirstLegalAgent, (s for s in range(3)), max_pieces=4)
    assert [g.seed for g in report.games] == [0, 1, 2]
    assert report.summary["n_games"] == 3


def test_fixed_horizon_truncates_without_game_over():
    report = evaluate(FirstLegalAgent, range(3), max_pieces=7)
    for rec in report.games:
        assert rec.pieces_placed == 7
        assert len(rec.actions) == 7
        assert rec.game_over is False
        assert rec.invalid_action is False
    assert report.summary["game_over_rate"] == 0.0
    assert report.summary["invalid_action_rate"] == 0.0
    assert report.summary["max_pieces"] == 7
    assert report.summary["n_games"] == 3
    assert report.summary["agent"] == FirstLegalAgent.name


def test_summary_agent_is_the_agent_name():
    assert evaluate(RandomAgent, [0], 5).summary["agent"] == RandomAgent().name
    assert evaluate(HeuristicAgent, [0], 5).summary["agent"] == HeuristicAgent().name


def test_evaluate_is_repeatable():
    a = evaluate(RandomAgent, range(4), max_pieces=30)
    b = evaluate(RandomAgent, range(4), max_pieces=30)
    assert a.games == b.games
    assert a.summary == b.summary


def test_runner_follows_the_documented_game_loop():
    """agent.reset(seed) before the first act, obs from env.reset(seed), one act per piece."""
    RecordingAgent.log = []
    seeds = [3, 8]
    evaluate(RecordingAgent, seeds, max_pieces=6)
    log = RecordingAgent.log

    # split the log into per-game chunks at each reset
    chunks, current = [], None
    for entry in log:
        if entry[0] == "reset":
            current = [entry]
            chunks.append(current)
        else:
            assert current is not None, "act() before any reset()"
            current.append(entry)
    assert [c[0][1] for c in chunks] == seeds

    for chunk, seed in zip(chunks, seeds):
        acts = chunk[1:]
        assert [a[1] for a in acts] == list(range(6))  # pieces_placed 0..5
        first_obs = TetrisEnv(max_pieces=6).reset(seed)
        assert acts[0][2] == first_obs.current_piece
        assert acts[0][3] == first_obs.next_piece
        assert acts[0][4] == len(first_obs.legal_actions)


def test_heuristic_baseline_survives_a_short_horizon():
    report = evaluate(HeuristicAgent, range(3), max_pieces=30)
    for rec in report.games:
        assert rec.invalid_action is False
        assert rec.pieces_placed == 30
        assert rec.game_over is False
    assert report.summary["invalid_action_rate"] == 0.0


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------


@pytest.mark.parametrize("factory", [RandomAgent, HeuristicAgent])
def test_actions_replay_to_the_same_outcome(factory):
    max_pieces = 60
    report = evaluate(factory, range(300, 304), max_pieces=max_pieces)
    for rec in report.games:
        env = replay(rec, max_pieces)
        assert_record_matches_env(rec, env)
        assert env.get_metrics()["game_over"] is rec.game_over
        assert len(rec.actions) == rec.pieces_placed
        assert rec.invalid_action is False


def test_random_play_reports_some_game_overs_and_they_replay():
    # random play on the 10x20 board tops out well before 300 pieces
    report = evaluate(RandomAgent, range(8), max_pieces=300)
    assert all(rec.game_over for rec in report.games)
    assert report.summary["game_over_rate"] == 1.0
    for rec in report.games:
        env = replay(rec, 300)
        assert env.get_metrics()["game_over"] is True
        assert_record_matches_env(rec, env)
        assert rec.pieces_placed < 300


def test_actions_are_rotation_column_pairs():
    report = evaluate(RandomAgent, [5], max_pieces=10)
    for rotation, column in report.games[0].actions:
        assert 0 <= rotation <= 3
        assert 0 <= column <= 9


# --------------------------------------------------------------------------
# Summary math
# --------------------------------------------------------------------------


def _expected_stats(values):
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / n)  # population, ddof=0
    return {
        "mean": mean,
        "std": std,
        "ci95": 1.96 * std / math.sqrt(n),
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def test_summary_statistics_are_recomputed_from_the_games():
    # 6 seeds (even n exercises the median convention), varied outcomes
    report = evaluate(RandomAgent, range(100, 106), max_pieces=60)
    games = report.games
    s = report.summary
    assert s["n_games"] == 6
    assert s["max_pieces"] == 60
    for metric in METRICS:
        values = [getattr(g, metric) for g in games]
        want = _expected_stats(values)
        got = s[metric]
        for key in STAT_KEYS:
            assert got[key] == pytest.approx(want[key], rel=1e-9, abs=1e-12), (metric, key)
    assert s["game_over_rate"] == pytest.approx(sum(g.game_over for g in games) / 6)
    assert s["invalid_action_rate"] == pytest.approx(sum(g.invalid_action for g in games) / 6)


def test_summary_uses_population_std_not_sample_std():
    report = evaluate(RandomAgent, range(100, 103), max_pieces=60)
    values = [g.pieces_placed for g in report.games]
    if len(set(values)) > 1:
        assert report.summary["pieces_placed"]["std"] == pytest.approx(statistics.pstdev(values))
        assert report.summary["pieces_placed"]["std"] != pytest.approx(statistics.stdev(values))


def test_summary_with_known_constant_outcomes():
    report = evaluate(FirstLegalAgent, range(4), max_pieces=5)
    p = report.summary["pieces_placed"]
    assert p["mean"] == 5 and p["std"] == 0 and p["ci95"] == 0
    assert p["min"] == p["median"] == p["max"] == 5


def test_summary_single_game():
    report = evaluate(FirstLegalAgent, [12], max_pieces=5)
    rec = report.games[0]
    for metric in METRICS:
        got = report.summary[metric]
        v = getattr(rec, metric)
        assert got["mean"] == v and got["min"] == v and got["median"] == v and got["max"] == v
        assert got["std"] == 0 and got["ci95"] == 0
    assert report.summary["n_games"] == 1


def test_summary_median_and_ci_on_a_known_mixture():
    # Seeds 10..15: even seeds play 6 pieces, odd seeds fail after 2 valid ones.
    report = evaluate(functools.partial(BadOnOddSeedAgent, 2), range(10, 16), max_pieces=6)
    values = [g.pieces_placed for g in report.games]
    assert values == [6, 2, 6, 2, 6, 2]
    s = report.summary["pieces_placed"]
    assert s["mean"] == pytest.approx(4.0)
    assert s["std"] == pytest.approx(2.0)  # population: sqrt(mean of 4) = 2
    assert s["ci95"] == pytest.approx(1.96 * 2.0 / math.sqrt(6))
    assert s["min"] == 2 and s["max"] == 6
    assert s["median"] == pytest.approx(4.0)  # even n: mean of the middle two


# --------------------------------------------------------------------------
# Invalid actions
# --------------------------------------------------------------------------


def _check_invalid_game(rec, valid_acts):
    assert rec.invalid_action is True
    assert rec.game_over is True
    # the bad action is not applied: only the valid acts were placed
    assert rec.pieces_placed == valid_acts
    assert [tuple(a) for a in rec.actions[:valid_acts]] == [(0, 0)] * valid_acts
    # Whether the offending action is itself appended to ``actions`` is not
    # specified; the valid prefix must be, and at most one extra entry exists.
    assert valid_acts <= len(rec.actions) <= valid_acts + 1
    env = replay(rec, 20, n_actions=valid_acts)
    assert_record_matches_env(rec, env)


def test_illegal_placement_is_recorded_as_invalid_game_over():
    report = evaluate(functools.partial(BadAfterKAgent, 2), range(3), max_pieces=20)
    for rec in report.games:
        _check_invalid_game(rec, 2)
    assert report.summary["invalid_action_rate"] == 1.0
    assert report.summary["game_over_rate"] == 1.0


def test_illegal_on_the_very_first_move():
    report = evaluate(functools.partial(BadAfterKAgent, 0), [4], max_pieces=20)
    rec = report.games[0]
    assert rec.invalid_action and rec.game_over
    assert rec.pieces_placed == 0
    assert rec.lines_cleared == 0 and rec.score == 0
    assert rec.final_holes == 0 and rec.final_aggregate_height == 0
    assert rec.final_bumpiness == 0 and rec.final_max_height == 0


def test_agent_exception_is_recorded_as_invalid_game_over():
    report = evaluate(functools.partial(RaisingAfterKAgent, 3), range(2), max_pieces=20)
    for rec in report.games:
        _check_invalid_game(rec, 3)
    assert report.summary["invalid_action_rate"] == 1.0


def test_returning_none_is_an_invalid_action():
    report = evaluate(NoneAgent, [0, 1], max_pieces=10)
    for rec in report.games:
        assert rec.invalid_action and rec.game_over
        assert rec.pieces_placed == 0


def test_removed_duplicate_placement_is_an_invalid_action():
    # the first 7 pieces contain an O, so the game is cut short
    report = evaluate(DuplicateOAgent, range(3), max_pieces=10)
    for rec in report.games:
        assert rec.invalid_action is True
        assert rec.game_over is True
        assert rec.pieces_placed <= 6
        assert all(tuple(a) == (0, 0) for a in rec.actions[: rec.pieces_placed])


def test_invalid_action_rate_with_a_mix_of_good_and_bad_games():
    seeds = range(10, 16)  # 3 odd (bad) and 3 even (good) seeds
    report = evaluate(functools.partial(BadOnOddSeedAgent, 2), seeds, max_pieces=6)
    s = report.summary
    assert s["invalid_action_rate"] == pytest.approx(0.5)
    assert s["game_over_rate"] == pytest.approx(0.5)  # good games only truncate
    for rec in report.games:
        if rec.seed % 2 == 1:
            _check_invalid_game_with_horizon(rec, 2, 6)
        else:
            assert rec.invalid_action is False
            assert rec.game_over is False
            assert rec.pieces_placed == 6


def _check_invalid_game_with_horizon(rec, valid_acts, max_pieces):
    assert rec.invalid_action is True and rec.game_over is True
    assert rec.pieces_placed == valid_acts
    env = replay(rec, max_pieces, n_actions=valid_acts)
    assert_record_matches_env(rec, env)


# --------------------------------------------------------------------------
# workers
# --------------------------------------------------------------------------


def test_results_do_not_depend_on_workers():
    seeds = range(60, 66)
    serial = evaluate(RandomAgent, seeds, max_pieces=40, workers=1)
    parallel = evaluate(RandomAgent, seeds, max_pieces=40, workers=2)
    assert [g.seed for g in parallel.games] == list(seeds)
    assert parallel.games == serial.games
    assert parallel.summary == serial.summary


def test_workers_with_invalid_actions_and_unordered_seeds():
    factory = functools.partial(BadOnOddSeedAgent, 2)
    seeds = [15, 10, 13, 12, 11, 14]
    serial = evaluate(factory, seeds, max_pieces=6, workers=1)
    parallel = evaluate(factory, seeds, max_pieces=6, workers=2)
    assert [g.seed for g in parallel.games] == seeds
    assert parallel.games == serial.games
    assert parallel.summary == serial.summary
    assert parallel.summary["invalid_action_rate"] == pytest.approx(0.5)


# --------------------------------------------------------------------------
# to_json
# --------------------------------------------------------------------------


def test_to_json_writes_a_parseable_file_with_required_keys(tmp_path):
    report = evaluate(RandomAgent, range(3), max_pieces=25)
    path = tmp_path / "report.json"
    report.to_json(path)
    assert path.exists()
    data = json.loads(path.read_text())

    for key in ("summary", "games", "rules_version", "eval_version"):
        assert key in data, key
    assert data["rules_version"] == "rules-v1"
    assert data["eval_version"] == "eval-v1"

    assert data["summary"] == json.loads(json.dumps(report.summary))
    assert len(data["games"]) == 3
    for rec, js in zip(report.games, data["games"]):
        for field in GAME_FIELDS:
            assert field in js, field
        for field in GAME_FIELDS:
            assert js[field] == json.loads(json.dumps(getattr(rec, field)))
        assert all(len(a) == 2 for a in js["actions"])
        # actions in the file replay to the recorded outcome
        env = TetrisEnv(max_pieces=25)
        env.reset(js["seed"])
        for rotation, column in js["actions"]:
            env.step(Placement(rotation, column))
        assert env.get_metrics()["score"] == js["score"]


def test_to_json_includes_invalid_games(tmp_path):
    report = evaluate(functools.partial(BadAfterKAgent, 1), [0, 1], max_pieces=10)
    path = tmp_path / "bad.json"
    report.to_json(path)
    data = json.loads(path.read_text())
    assert [g["invalid_action"] for g in data["games"]] == [True, True]
    assert data["summary"]["invalid_action_rate"] == 1.0


def test_gamerecord_is_a_dataclass_with_the_documented_fields():
    assert dataclasses.is_dataclass(GameRecord)
    names = {f.name for f in dataclasses.fields(GameRecord)}
    assert set(GAME_FIELDS) <= names

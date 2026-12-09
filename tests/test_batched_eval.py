"""Lockstep batched evaluation (docs/sft_spec.md section 4) against the reference evaluate()."""

import dataclasses

import pytest

from blockmind.agents import HeuristicAgent
from blockmind.evaluation import EvalReport, evaluate, evaluate_batched
from blockmind.llm import AgentPolicyAdapter, BatchPolicy
from blockmind.tetris import Placement

SEEDS = [200_000, 200_001, 200_002, 200_003, 200_004, 200_005]


def as_dicts(report: EvalReport) -> list[dict]:
    return [dataclasses.asdict(g) for g in report.games]


class AlwaysNone:
    name = "always-none"

    def act_batch(self, observations):
        return [(None, "nope") for _ in observations]


class IllegalAfterK:
    """Plays the first legal action for k steps per game, then an illegal placement."""

    name = "illegal-after-k"

    def __init__(self, k):
        self.k = k

    def act_batch(self, observations):
        out = []
        for o in observations:
            if o.pieces_placed >= self.k:
                out.append((Placement(rotation=9, column=99), '{"action": 999}'))
            else:
                out.append((o.legal_actions[0], '{"action": 1}'))
        return out


class Garbage:
    name = "garbage"

    def act_batch(self, observations):
        return [(None, f"hello {i}") for i, _ in enumerate(observations)]


class FirstLegal:
    name = "first-legal"

    def act_batch(self, observations):
        return [(o.legal_actions[0], '{"action": 1}') for o in observations]


class WrongLength:
    name = "wrong-length"

    def act_batch(self, observations):
        return []


class Recording:
    """Wraps a policy and records the batch sizes it was called with."""

    def __init__(self, inner):
        self.inner, self.name, self.sizes = inner, inner.name, []

    def act_batch(self, observations):
        self.sizes.append(len(observations))
        return self.inner.act_batch(observations)


# ---------------------------------------------------------------- parity


@pytest.fixture(scope="module")
def reference():
    return evaluate(HeuristicAgent, SEEDS, 30)


@pytest.mark.parametrize("batch_size", [1, 3, 4, 64])
def test_parity_with_evaluate(reference, batch_size):
    rep = evaluate_batched(AgentPolicyAdapter(HeuristicAgent()), SEEDS, max_pieces=30, batch_size=batch_size)
    assert as_dicts(rep) == as_dicts(reference)
    # summaries agree on every shared key
    for k, v in reference.summary.items():
        assert rep.summary[k] == v


def test_game_order_follows_seed_order(reference):
    shuffled = [SEEDS[3], SEEDS[0], SEEDS[5], SEEDS[1]]
    rep = evaluate_batched(AgentPolicyAdapter(HeuristicAgent()), shuffled, max_pieces=30, batch_size=2)
    assert [g.seed for g in rep.games] == shuffled
    by_seed = {g.seed: dataclasses.asdict(g) for g in reference.games}
    assert [dataclasses.asdict(g) for g in rep.games] == [by_seed[s] for s in shuffled]


def test_lockstep_batches_and_refill():
    pol = Recording(AgentPolicyAdapter(HeuristicAgent()))
    evaluate_batched(pol, SEEDS, max_pieces=5, batch_size=4)
    assert pol.sizes[0] == 4
    assert max(pol.sizes) == 4
    # all games run exactly 5 pieces: 6 games * 5 decisions
    assert sum(pol.sizes) == 30
    # the two pending seeds are pulled in as the first four finish, so the batch is refilled
    assert pol.sizes == [4] * 5 + [2] * 5


def test_protocol_and_adapter():
    pol = AgentPolicyAdapter(HeuristicAgent())
    assert isinstance(pol, BatchPolicy)
    assert pol.name == HeuristicAgent().name


def test_adapter_turns_agent_exception_into_none():
    class Boom:
        name = "boom"

        def reset(self, seed):
            pass

        def act(self, obs):
            raise RuntimeError("x")

    rep = evaluate_batched(AgentPolicyAdapter(Boom()), SEEDS[:2], max_pieces=10)
    assert all(g.invalid_action and g.game_over and g.actions == [] for g in rep.games)


# ---------------------------------------------------------------- invalid handling


def test_always_none():
    rep = evaluate_batched(AlwaysNone(), SEEDS, max_pieces=30, batch_size=4)
    for g in rep.games:
        assert g.invalid_action and g.game_over
        assert g.actions == [] and g.pieces_placed == 0
    assert rep.summary["invalid_action_rate"] == 1.0
    assert rep.summary["game_over_rate"] == 1.0
    llm = rep.summary["llm"]
    assert llm["parse_failures"] == len(SEEDS) == llm["decisions"]
    assert len(llm["sample_replies"]) == len(SEEDS)
    assert all(not s["parsed_ok"] and s["reply"] == "nope" and s["step"] == 0 for s in llm["sample_replies"])


@pytest.mark.parametrize("k", [0, 1, 3])
def test_illegal_action_after_k_steps(k):
    rep = evaluate_batched(IllegalAfterK(k), SEEDS[:3], max_pieces=30, batch_size=2)
    for g in rep.games:
        assert g.invalid_action and g.game_over
        assert len(g.actions) == k  # the illegal action is neither recorded nor applied
        assert g.pieces_placed == k
    llm = rep.summary["llm"]
    assert llm["decisions"] == 3 * (k + 1)
    # an illegal-but-non-None placement is not a parse failure
    assert llm["parse_failures"] == 0


def test_illegal_matches_reference_evaluate():
    class RefIllegal:
        name = "illegal-after-3"

        def reset(self, seed):
            pass

        def act(self, obs):
            return Placement(9, 99) if obs.pieces_placed >= 3 else obs.legal_actions[0]

    ref = evaluate(RefIllegal, SEEDS[:3], 30)
    rep = evaluate_batched(IllegalAfterK(3), SEEDS[:3], 30, batch_size=3)
    assert as_dicts(rep) == as_dicts(ref)


def test_garbage_text_counts_and_sample_cap():
    seeds = list(range(200_000, 200_030))
    rep = evaluate_batched(Garbage(), seeds, max_pieces=30, batch_size=8)
    llm = rep.summary["llm"]
    assert llm["parse_failures"] == 30
    assert len(llm["sample_replies"]) == 20  # capped
    assert all(s["reply"].startswith("hello") for s in llm["sample_replies"])


def test_samples_list_failures_before_successes():
    class Mixed:
        name = "mixed"

        def act_batch(self, observations):
            out = []
            for o in observations:
                if o.pieces_placed == 2:
                    out.append((None, "bad"))
                else:
                    out.append((o.legal_actions[0], '{"action": 1}'))
            return out

    rep = evaluate_batched(Mixed(), SEEDS[:4], max_pieces=30, batch_size=4)
    samples = rep.summary["llm"]["sample_replies"]
    assert rep.summary["llm"]["parse_failures"] == 4
    assert rep.summary["llm"]["decisions"] == 4 * 3
    assert len(samples) == 12  # 4 failures + 8 successes, under the cap
    assert [s["parsed_ok"] for s in samples] == [False] * 4 + [True] * 8
    assert {s["step"] for s in samples[:4]} == {2}


def test_failures_take_priority_when_cap_is_hit():
    class FailAtThree:
        name = "fail-at-three"

        def act_batch(self, observations):
            return [
                (None, "bad") if o.pieces_placed == 3 else (o.legal_actions[0], '{"action": 1}')
                for o in observations
            ]

    # 6 games * 3 successes + 6 failures = 24 decisions, over the cap of 20; the successes come first
    # chronologically but failures must still be listed first.
    rep = evaluate_batched(FailAtThree(), SEEDS, max_pieces=40, batch_size=6)
    samples = rep.summary["llm"]["sample_replies"]
    assert rep.summary["llm"]["decisions"] == 24
    assert len(samples) == 20
    assert [s["parsed_ok"] for s in samples] == [False] * 6 + [True] * 14


def test_timing_fields_and_summary_shape(reference):
    rep = evaluate_batched(FirstLegal(), SEEDS[:2], max_pieces=5)
    s = rep.summary
    assert s["wall_seconds"] >= 0 and s["decisions_per_second"] >= 0
    assert s["llm"]["decisions"] == 10 and s["llm"]["parse_failures"] == 0
    for key in reference.summary:  # same keys as evaluate()
        assert key in s


def test_report_json_roundtrip(tmp_path):
    import json

    rep = evaluate_batched(AlwaysNone(), SEEDS[:2], max_pieces=5)
    p = tmp_path / "out" / "r.json"
    rep.to_json(p)
    payload = json.loads(p.read_text())
    assert payload["summary"]["llm"]["parse_failures"] == 2
    assert len(payload["games"]) == 2


def test_progress_callback():
    calls = []
    evaluate_batched(FirstLegal(), SEEDS[:3], 3, batch_size=2, progress=lambda d, t: calls.append((d, t)))
    assert calls[-1] == (3, 3) and all(t == 3 for _, t in calls)


# ---------------------------------------------------------------- errors


def test_empty_seeds_raises():
    with pytest.raises(ValueError):
        evaluate_batched(FirstLegal(), [], max_pieces=10)


def test_bad_batch_size_raises():
    with pytest.raises(ValueError):
        evaluate_batched(FirstLegal(), SEEDS, max_pieces=10, batch_size=0)


def test_wrong_result_count_raises():
    with pytest.raises(RuntimeError):
        evaluate_batched(WrongLength(), SEEDS[:2], max_pieces=10)

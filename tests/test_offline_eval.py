"""Offline evaluation metrics (docs/sft_spec.md section 4) on stubbed and tiny-model generators."""

import json

import pytest

from blockmind.training import offline_eval as oe
from blockmind.training import sft
from test_sft import make_records, tiny_model_dir, tokenizer, write_jsonl  # noqa: F401  (fixtures)


def rec(i, piece, n_actions, teacher_idx, scores):
    return {
        "id": f"r{i}", "current_piece": piece,
        "legal_actions": [[0, c] for c in range(n_actions)],
        "teacher_action_index": teacher_idx, "teacher_scores": scores,
    }


def canned_records():
    return [
        rec(0, "T", 4, 1, [1.0, 5.0, 3.0, 2.0]),       # teacher best = action 2 (score 5)
        rec(1, "T", 4, 1, [1.0, 5.0, 3.0, 2.0]),
        rec(2, "I", 3, 0, [4.0, 4.0, -1e9]),           # tie for best between actions 1 and 2
        rec(3, "I", 3, 0, [4.0, 4.0, -1e9]),
        rec(4, "O", 3, 2, [-1e9, 0.5, 2.0]),
        rec(5, "O", 3, 2, [-1e9, 0.5, 2.0]),
        rec(6, "S", 2, 0, [1.0, 0.0]),
    ]


CANNED_REPLIES = [
    '{"action": 2}',            # exact, regret 0
    '{"action": 3}',            # valid, wrong: regret 2
    '{"action": 2}',            # valid, not the teacher index but ties best: regret 0, not exact
    '{"action": 3}',            # chose a top-out move (-1e9): counted separately, no regret
    ' {"action": 2 } \n',       # valid with whitespace, wrong: regret 1.5
    '{"action": 7}',            # well formed but out of range
    'I think {"action": 1}',    # malformed
]


def test_metrics_math_on_canned_outputs():
    m = oe.compute_metrics(canned_records(), CANNED_REPLIES)
    assert m["n"] == 7
    assert m["exact_match"] == pytest.approx(1 / 7)
    assert m["parse_success_rate"] == pytest.approx(6 / 7)      # all but the prose reply
    assert m["out_of_range_rate"] == pytest.approx(1 / 7)
    assert m["invalid_rate"] == pytest.approx(2 / 7)
    # regrets over valid, non-top-out replies: 0, 2, 0, 1.5
    assert m["n_regret"] == 4
    assert m["mean_regret"] == pytest.approx((0 + 2 + 0 + 1.5) / 4)
    assert m["topout_choice_count"] == 1
    assert m["topout_choice_rate"] == pytest.approx(1 / 7)
    assert m["best_score_rate"] == pytest.approx(2 / 7)          # records 0 and 2
    pp = m["per_piece"]
    assert pp["T"] == {"n": 2, "exact_match": 0.5, "invalid_rate": 0.0}
    assert pp["I"] == {"n": 2, "exact_match": 0.0, "invalid_rate": 0.0}
    assert pp["O"] == {"n": 2, "exact_match": 0.0, "invalid_rate": 0.5}
    assert pp["S"] == {"n": 1, "exact_match": 0.0, "invalid_rate": 1.0}
    assert {s["id"] for s in m["sample_invalid_replies"]} == {"r5", "r6"}


def test_metrics_edge_cases():
    # nothing valid: no regret, no crash
    m = oe.compute_metrics(canned_records()[:2], ["", "{}"])
    assert m["exact_match"] == 0 and m["invalid_rate"] == 1 and m["mean_regret"] is None
    assert m["parse_success_rate"] == 0
    # "action": 0 and negatives are not valid actions
    m = oe.compute_metrics(canned_records()[:1], ['{"action": 0}'])
    assert m["invalid_rate"] == 1
    # empty input
    m = oe.compute_metrics([], [])
    assert m["n"] == 0 and m["exact_match"] is None
    with pytest.raises(ValueError):
        oe.compute_metrics(canned_records()[:2], ["{}"])


def test_evaluate_records_batches_and_uses_stub_generator():
    recs = canned_records()
    calls = []

    def stub(batch):
        calls.append(len(batch))
        return [CANNED_REPLIES[int(r["id"][1:])] for r in batch]

    m = oe.evaluate_records(recs, stub, batch_size=3)
    assert calls == [3, 3, 1]
    assert m == oe.compute_metrics(recs, CANNED_REPLIES)
    with pytest.raises(ValueError):
        oe.evaluate_records(recs, lambda b: ["x"], batch_size=3)


def test_perfect_teacher_replies_on_real_records():
    recs = make_records(n_games=2, steps=6)
    replies = [json.dumps({"action": r["teacher_action_index"] + 1}) for r in recs]
    m = oe.compute_metrics(recs, replies)
    assert m["exact_match"] == 1 and m["invalid_rate"] == 0 and m["mean_regret"] == 0
    assert m["best_score_rate"] == 1 and m["topout_choice_count"] == 0


def test_hf_generator_with_tiny_model_left_padding(tiny_model_dir, tokenizer):
    model, tok, device = oe.load_model_and_tokenizer(tiny_model_dir, device="cpu")
    assert tok.padding_side == "left" and device == "cpu"
    recs = make_records(n_games=1, steps=4)
    gen = oe.HFGenerator(model, tok, device, max_new_tokens=4)
    texts = gen(recs)
    assert len(texts) == 4 and all(isinstance(t, str) for t in texts)
    # batching must not change greedy output: same records one at a time (left padding is correct)
    singles = [gen([r])[0] for r in recs]
    assert singles == texts
    m = oe.evaluate_records(recs, gen, batch_size=2)
    assert m["n"] == 4 and 0 <= m["invalid_rate"] <= 1


@pytest.mark.slow
def test_cli_end_to_end_with_adapter(tmp_path, tiny_model_dir, tokenizer):
    recs = make_records(n_games=2, steps=5)
    data = write_jsonl(tmp_path / "val.jsonl", recs)
    cfg = sft.SFTConfig(
        run_name="r", output_root=str(tmp_path / "runs"), model_name=tiny_model_dir,
        train_file=str(data), val_file=None, max_steps=2, per_device_batch_size=2, grad_accum=1,
        use_cpu=True, save_steps=0, eval_steps=0,
    )
    run = sft.run_sft(cfg)
    out = tmp_path / "out" / "m.json"
    oe.main(["--model", tiny_model_dir, "--adapter", str(run / "adapter"), "--data", str(data),
             "--n", "6", "--batch-size", "3", "--out", str(out), "--device", "cpu"])
    res = json.loads(out.read_text())
    assert res["n"] == 6 and res["config"]["adapter"] == str(run / "adapter")

"""GRPO rollout rewards, advantage/loss maths and a tiny end-to-end run (docs/grpo_spec.md)."""

import json
import math

import pytest

from blockmind.rl import grpo
from blockmind.rl.rollout import (RewardConfig, continuation_agent, make_state_pool, reward_from_components,
                                  rollout_components)

WEIGHTS = json.load(open("results/m2/tuning_summary.json"))["selected_weights"]


# --------------------------------------------------------------------------------------
# rollouts
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def states():
    return make_state_pool([1_500_000, 1_500_001], WEIGHTS, max_pieces=60, every=7)


def test_state_pool_is_deterministic(states):
    again = make_state_pool([1_500_000, 1_500_001], WEIGHTS, max_pieces=60, every=7)
    assert [(s.seed, s.step) for s in states] == [(s.seed, s.step) for s in again]
    assert [s.env.get_observation() for s in states] == [s.env.get_observation() for s in again]
    assert all(s.step % 7 == 6 for s in states)


def test_rollout_is_fair_and_leaves_state_untouched(states):
    agent = continuation_agent("1ply", WEIGHTS)
    st = states[3]
    before = st.env.get_observation()
    a = before.legal_actions[0]
    c1 = rollout_components(st.env, a, 5, agent)
    c2 = rollout_components(st.env, a, 5, agent)
    assert c1 == c2  # identical future pieces for every candidate of a state
    assert st.env.get_observation() == before  # the snapshot is not consumed
    assert c1["pieces"] == 6 or c1["topped_out"]


def test_horizon_zero_reward_is_the_one_ply_heuristic(states):
    """With horizon 0 and line_term='lines' the reward equals the 1-ply heuristic value (D-021)."""
    agent = continuation_agent("1ply", WEIGHTS)
    cfg = RewardConfig(horizon=0, line_term="lines", terminal_coef=1.0)
    for st in states[:4]:
        obs = st.env.get_observation()
        for a, s in zip(obs.legal_actions, agent.scores(obs)):
            c = rollout_components(st.env, a, 0, agent)
            r = reward_from_components(c, cfg, WEIGHTS)
            if s == -math.inf:  # the heuristic marks top-outs -inf; the reward subtracts the penalty instead
                assert c["topped_out"]
            else:
                assert not c["topped_out"] and r == pytest.approx(s)


def test_reward_invalid_and_score_term():
    cfg = RewardConfig(invalid_penalty=7.0)
    assert reward_from_components(None, cfg, WEIGHTS) == -7.0
    c = {"lines": 4, "score": 800, "holes": 0, "aggregate_height": 0, "bumpiness": 0, "topped_out": False}
    lines = reward_from_components(c, RewardConfig(line_term="lines"), WEIGHTS)
    score = reward_from_components(c, RewardConfig(line_term="score"), WEIGHTS)
    assert lines == pytest.approx(4 * WEIGHTS["lines"]) and score == pytest.approx(8 * WEIGHTS["lines"])
    with pytest.raises(ValueError):
        reward_from_components(c, RewardConfig(line_term="nope"), WEIGHTS)


# --------------------------------------------------------------------------------------
# maths
# --------------------------------------------------------------------------------------


def test_group_advantages():
    adv = grpo.group_advantages([1, 1, 1, 1, 0, 2, 0, 2], 4)
    assert adv[:4] == [0, 0, 0, 0]
    assert adv[4:] == pytest.approx([-1, 1, -1, 1], abs=1e-3)
    assert grpo.group_advantages([0, 2], 2, scale=False) == [-1.0, 1.0]
    with pytest.raises(ValueError):
        grpo.group_advantages([1, 2, 3], 2)


def test_trim_completion():
    assert grpo.trim_completion([5, 6, 99, 0, 0], {99}, 0) == [5, 6, 99]
    assert grpo.trim_completion([5, 6, 0, 0], {99}, 0) == [5, 6]


def test_token_loss_gradient_and_kl():
    import torch

    logp = torch.tensor([-0.5, -1.0], requires_grad=True)
    ref = torch.tensor([-0.5, -2.0])
    adv = torch.tensor([2.0, 2.0])
    loss, kl = grpo.grpo_token_loss(logp, ref, adv, beta=0.1)
    assert float(kl[0]) == pytest.approx(0.0)  # same log-prob -> zero KL
    assert float(kl[1]) > 0
    loss.sum().backward()
    d = ref - logp.detach()
    expected = -adv + 0.1 * (1 - torch.exp(d))  # d/dlogp of [-A*ratio + beta*(e^d - d - 1)]
    assert torch.allclose(logp.grad, expected)


# --------------------------------------------------------------------------------------
# model-level: log-probs and a tiny run
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_dirs(tmp_path_factory):
    """Tiny random Qwen2 (real tokenizer) plus a non-trivial 'SFT' LoRA adapter for it."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      tie_word_embeddings=True, pad_token_id=tok.pad_token_id)
    root = tmp_path_factory.mktemp("grpo_tiny")
    Qwen2ForCausalLM(cfg).save_pretrained(root / "model")
    tok.save_pretrained(root / "model")
    m = get_peft_model(Qwen2ForCausalLM.from_pretrained(root / "model"),
                       LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    m.save_pretrained(root / "sft")
    return str(root / "model"), str(root / "sft")


def _cfg(tmp_path, model_dir, sft_dir, **over):
    base = dict(run_name="t", output_root=str(tmp_path), model_name=model_dir, sft_adapter=sft_dir,
                tuning_file="results/m2/tuning_summary.json", n_seeds=1, state_max_pieces=30, n_eval_seeds=1,
                n_eval_states=4, steps=2, states_per_step=2, group_size=4, max_new_tokens=6, micro_batch=3,
                eval_every=0, save_every=0, use_cpu=True, lr=1e-2)
    base.update(over)
    return grpo.GRPOConfig(**base)


def test_completion_logprobs_match_full_forward(tmp_path, tiny_dirs):
    import torch

    model, tok, dev = grpo.build_policy(_cfg(tmp_path, *tiny_dirs))
    p_ids = [[1, 2, 3, 4], [7, 8]]
    c_ids = [[10, 11], [12, 13, 14]]
    got = grpo.completion_logprobs(model, p_ids, c_ids, dev)
    for p, c, g in zip(p_ids, c_ids, got):
        logits = model(input_ids=torch.tensor([p + c])).logits[0].float()
        lp = torch.log_softmax(logits, -1)
        ref = torch.stack([lp[len(p) - 1 + j, t] for j, t in enumerate(c)])
        assert torch.allclose(g, ref, atol=1e-5)


def test_tiny_run_updates_policy_not_reference(tmp_path, tiny_dirs, monkeypatch):
    """Random tiny models emit unparseable text, so rewards are faked to vary within each group."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    def fake_scores(states, texts, group_size, rcfg, weights, agent):
        rewards = [float(k % group_size) for k in range(len(texts))]
        return rewards, [None] * len(texts), [None] * len(texts)

    monkeypatch.setattr(grpo, "score_samples", fake_scores)
    cfg = _cfg(tmp_path, *tiny_dirs)
    run = grpo.run_grpo(cfg)
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    train_rows = [r for r in rows if "reward_mean" in r]
    assert len(train_rows) == 2 and all(r["n_trained_seqs"] > 0 for r in train_rows)
    assert all(math.isfinite(r["loss"]) and r["grad_norm"] > 0 for r in train_rows)
    assert train_rows[0]["kl"] == pytest.approx(0.0, abs=1e-6)  # fresh LoRA starts at the reference
    assert sum("eval_reward" in r for r in rows) == 2  # start and end
    assert (run / "adapter" / "adapter_config.json").exists()

    # reference = base + merged SFT; the trained adapter moves the policy away from it
    base = AutoModelForCausalLM.from_pretrained(cfg.model_name)
    ref = PeftModel.from_pretrained(base, cfg.sft_adapter).merge_and_unload()
    pol = PeftModel.from_pretrained(ref, str(run / "adapter"))
    x = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        l_pol = pol(input_ids=x).logits
        with pol.disable_adapter():
            l_ref = pol(input_ids=x).logits
        base2 = AutoModelForCausalLM.from_pretrained(cfg.model_name)
        l_sft = PeftModel.from_pretrained(base2, cfg.sft_adapter)(input_ids=x).logits
    assert torch.allclose(l_ref, l_sft, atol=1e-5)
    assert not torch.allclose(l_pol, l_ref, atol=1e-4)


def test_config_overrides_and_validation():
    cfg = grpo.load_config(None, ["lr=5e-6", "group_size=4", "prompt_version=prompt-v1"])
    assert cfg.lr == 5e-6 and cfg.group_size == 4
    with pytest.raises(ValueError):
        grpo.load_config(None, ["nope=1"])
    with pytest.raises(ValueError):
        grpo.load_config(None, ["prompt_version=prompt-v9"])


def test_tiny_run_with_gradient_checkpointing(tmp_path, tiny_dirs, monkeypatch):
    """D-022: the Kaggle config trains with gradient checkpointing; the update must still happen."""
    def fake_scores(states, texts, group_size, rcfg, weights, agent):
        return [float(k % group_size) for k in range(len(texts))], [None] * len(texts), [None] * len(texts)

    monkeypatch.setattr(grpo, "score_samples", fake_scores)
    run = grpo.run_grpo(_cfg(tmp_path, *tiny_dirs, gradient_checkpointing=True, steps=1))
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if "reward_mean" in l]
    assert rows[0]["n_trained_seqs"] > 0 and rows[0]["grad_norm"] > 0

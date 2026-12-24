"""Stacked adapters: base adapter merged into the weights, then a second adapter applied on top.

Uses a tiny random Qwen2 model plus the real (cached) Qwen tokenizer; no weights are downloaded.
"""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from blockmind.agents import HeuristicAgent  # noqa: E402
from blockmind.experiments import eval_llm  # noqa: E402
from blockmind.llm import HFPolicy  # noqa: E402
from blockmind.tetris import TetrisEnv  # noqa: E402
from blockmind.training import offline_eval as oe  # noqa: E402
from test_sft import make_records, write_jsonl  # noqa: E402

TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
    cfg = transformers.Qwen2Config(
        vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        tie_word_embeddings=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        bos_token_id=None,
    )
    torch.manual_seed(0)
    d = tmp_path_factory.mktemp("tiny-qwen-stacked")
    transformers.Qwen2ForCausalLM(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


def _make_adapter(tiny_dir, out_dir, seed, base_adapter=None):
    """Save a LoRA adapter with non-zero lora_B so it changes the outputs.

    With `base_adapter`, the adapter is trained (here: randomised) on top of the merged base model,
    as the GRPO trainer does.
    """
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32)
    if base_adapter is not None:
        model = peft.PeftModel.from_pretrained(model, base_adapter).merge_and_unload()
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    pm = peft.get_peft_model(model, cfg)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in pm.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
    pm.save_pretrained(out_dir)
    return str(out_dir)


@pytest.fixture(scope="module")
def adapter_a(tiny_dir, tmp_path_factory):
    return _make_adapter(tiny_dir, tmp_path_factory.mktemp("adapter_sft"), seed=1)


@pytest.fixture(scope="module")
def adapter_b(tiny_dir, adapter_a, tmp_path_factory):
    return _make_adapter(tiny_dir, tmp_path_factory.mktemp("adapter_grpo"), seed=2, base_adapter=adapter_a)


@pytest.fixture(scope="module")
def observations():
    obs = []
    for seed in range(300_000, 300_003):
        env = TetrisEnv(max_pieces=50)
        o = env.reset(seed)
        agent = HeuristicAgent()
        for _ in range(2):
            obs.append(o)
            o = env.step(agent.act(o)).observation
    return obs


def _manual_stack(tiny_dir, base=None, top=None):
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32)
    if base is not None:
        model = peft.PeftModel.from_pretrained(model, base).merge_and_unload()
    if top is not None:
        model = peft.PeftModel.from_pretrained(model, top)
    return model.eval()


def _logits(model, ids):
    with torch.inference_mode():
        return model(input_ids=ids).logits


def _policy(tiny_dir, **kw):
    return HFPolicy(tiny_dir, device="cpu", dtype="fp32", max_new_tokens=6, batch_size=4, **kw)


def test_adapters_change_outputs(tiny_dir, adapter_a, adapter_b):
    ids = torch.arange(1, 17).unsqueeze(0)
    plain = _logits(_manual_stack(tiny_dir), ids)
    assert not torch.allclose(plain, _logits(_manual_stack(tiny_dir, top=adapter_a), ids), atol=1e-5)
    stacked = _logits(_manual_stack(tiny_dir, adapter_a, adapter_b), ids)
    assert not torch.allclose(stacked, _logits(_manual_stack(tiny_dir, top=adapter_b), ids), atol=1e-5)


def test_stacked_policy_matches_manual_stack(tiny_dir, adapter_a, adapter_b, observations):
    policy = _policy(tiny_dir, base_adapter_path=adapter_a, adapter_path=adapter_b)
    manual = _manual_stack(tiny_dir, adapter_a, adapter_b).to("cpu")
    ids = torch.arange(1, 25).unsqueeze(0)
    assert torch.allclose(_logits(policy.model, ids), _logits(manual, ids), atol=1e-5)

    ref = _policy(tiny_dir)
    ref.model = manual
    assert policy.act_batch(observations) == ref.act_batch(observations)
    assert policy.name == f"hf:{tiny_dir}+sft:{adapter_a.rsplit('/', 1)[-1]}+lora:{adapter_b.rsplit('/', 1)[-1]}"


def test_stacked_policy_merge_adapter(tiny_dir, adapter_a, adapter_b):
    merged = _policy(tiny_dir, base_adapter_path=adapter_a, adapter_path=adapter_b, merge_adapter=True)
    manual = _manual_stack(tiny_dir, adapter_a, adapter_b)
    ids = torch.arange(1, 25).unsqueeze(0)
    assert torch.allclose(_logits(merged.model, ids), _logits(manual, ids), atol=1e-4)


def test_base_adapter_none_equals_old_path(tiny_dir, adapter_a, observations):
    new = _policy(tiny_dir, adapter_path=adapter_a, base_adapter_path=None)
    old = _manual_stack(tiny_dir, top=adapter_a)
    ids = torch.arange(1, 25).unsqueeze(0)
    assert torch.allclose(_logits(new.model, ids), _logits(old, ids), atol=1e-5)
    ref = _policy(tiny_dir)
    ref.model = old
    assert new.act_batch(observations) == ref.act_batch(observations)
    assert new.name == f"hf:{tiny_dir}+lora:{adapter_a.rsplit('/', 1)[-1]}"
    assert "+sft:" not in new.name


def test_offline_eval_records_base_adapter(tmp_path, tiny_dir, adapter_a, adapter_b):
    data = write_jsonl(tmp_path / "val.jsonl", make_records(n_games=1, steps=3))
    res = oe.run_offline_eval(tiny_dir, str(data), adapter_b, 3, 2, 0, "cpu", 6, None, oe.PROMPT_VERSION,
                              adapter_a)
    assert res["config"]["base_adapter"] == adapter_a
    assert res["config"]["adapter"] == adapter_b
    assert res["n"] == 3
    res_none = oe.run_offline_eval(tiny_dir, str(data), adapter_a, 2, device="cpu", max_new_tokens=4)
    assert res_none["config"]["base_adapter"] is None


def test_load_model_and_tokenizer_stacks(tiny_dir, adapter_a, adapter_b):
    model, _tok, dev = oe.load_model_and_tokenizer(tiny_dir, adapter_b, "cpu", None, adapter_a)
    assert dev == "cpu"
    ids = torch.arange(1, 25).unsqueeze(0)
    assert torch.allclose(_logits(model, ids), _logits(_manual_stack(tiny_dir, adapter_a, adapter_b), ids),
                          atol=1e-5)


def test_eval_llm_cli_records_base_adapter(tmp_path, tiny_dir, adapter_a, adapter_b):
    out = tmp_path / "res.json"
    rc = eval_llm.main([
        "--model", tiny_dir, "--base-adapter", adapter_a, "--adapter", adapter_b,
        "--device", "cpu", "--n", "2", "--max-pieces", "3", "--batch-size", "2",
        "--max-new-tokens", "6", "--out", str(out),
    ])
    assert rc == 0
    summary = json.loads(out.read_text())["summary"]
    assert summary["run"]["base_adapter"] == adapter_a
    assert summary["run"]["adapter"] == adapter_b


def test_eval_llm_cli_seed_offset_selects_later_seeds(tmp_path, tiny_dir):
    from blockmind.seeds import DEV_SEEDS

    out = tmp_path / "res.json"
    rc = eval_llm.main([
        "--model", tiny_dir, "--device", "cpu", "--n", "2", "--seed-offset", "3", "--max-pieces", "2",
        "--batch-size", "2", "--max-new-tokens", "6", "--out", str(out),
    ])
    assert rc == 0
    data = json.loads(out.read_text())
    assert sorted(g["seed"] for g in data["games"]) == list(DEV_SEEDS)[3:5]
    assert data["summary"]["run"]["seed_offset"] == 3

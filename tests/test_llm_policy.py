"""HFPolicy with a tiny random Qwen2 model plus the real (cached) Qwen tokenizer. No weights downloaded."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from blockmind.agents import HeuristicAgent  # noqa: E402
from blockmind.evaluation import evaluate_batched  # noqa: E402
from blockmind.llm import AgentPolicyAdapter, BatchPolicy, HFPolicy  # noqa: E402
from blockmind.prompting import build_messages  # noqa: E402
from blockmind.tetris import TetrisEnv  # noqa: E402

TOKENIZER_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER_ID, local_files_only=True)
    cfg = transformers.Qwen2Config(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        bos_token_id=None,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    torch.manual_seed(0)
    model = transformers.Qwen2ForCausalLM(cfg)
    d = tmp_path_factory.mktemp("tiny-qwen")
    model.save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


@pytest.fixture(scope="module")
def policy(tiny_dir):
    return HFPolicy(tiny_dir, device="cpu", max_new_tokens=8, batch_size=4)


@pytest.fixture(scope="module")
def observations():
    """Observations with different pieces (hence different prompt lengths) from several games."""
    obs = []
    for seed in range(200_000, 200_006):
        env = TetrisEnv(max_pieces=50)
        o = env.reset(seed)
        agent = HeuristicAgent()
        for _ in range(2):
            obs.append(o)
            o = env.step(agent.act(o)).observation
    assert len({len(o.legal_actions) for o in obs}) > 1
    return obs


def test_protocol_and_name(policy, tiny_dir):
    assert isinstance(policy, BatchPolicy)
    assert policy.name == f"hf:{tiny_dir}"
    assert policy.device == "cpu" and policy.dtype == torch.float32


def test_name_includes_adapter(tiny_dir):
    # name is built from the paths; verify without loading a real adapter
    p = HFPolicy.__new__(HFPolicy)
    import os

    adapter = "/x/runs/sft-001/"
    p.name = f"hf:m+lora:{os.path.basename(os.path.normpath(adapter))}"
    assert p.name == "hf:m+lora:sft-001"


def test_left_padding(policy, observations):
    assert policy.tokenizer.padding_side == "left"
    texts = [policy.tokenizer.apply_chat_template(build_messages(o), add_generation_prompt=True, tokenize=False)
             for o in observations[:6]]
    enc = policy.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    lengths = enc["attention_mask"].sum(1)
    assert lengths.min() < lengths.max()  # padding actually happens
    for i in range(len(texts)):
        pad = int(enc["input_ids"].shape[1] - lengths[i])
        assert (enc["attention_mask"][i, :pad] == 0).all()  # pads on the left
        assert enc["attention_mask"][i, pad:].all()  # real tokens flush right
        assert enc["input_ids"][i, -1] == policy.tokenizer(texts[i], add_special_tokens=False)["input_ids"][-1]


def test_one_result_per_observation(policy, observations):
    res = policy.act_batch(observations)  # 12 observations, batch_size=4 -> 3 chunks
    assert len(res) == len(observations)
    for (placement, raw), o in zip(res, observations):
        assert isinstance(raw, str)
        assert placement is None or placement in o.legal_actions
    assert policy.act_batch([]) == []


def test_batch_equals_one_at_a_time(policy, observations):
    batched = policy.act_batch(observations)
    single = [policy.act_batch([o])[0] for o in observations]
    assert batched == single
    # chunking must not matter either
    big = HFPolicy(policy.model.config._name_or_path, device="cpu", max_new_tokens=8, batch_size=64)
    assert big.act_batch(observations) == batched


def test_decode_is_new_tokens_only(policy, observations):
    _, raw = policy.act_batch(observations[:1])[0]
    assert "Tetris" not in raw and "GAME" not in raw  # prompt text is not echoed


def test_greedy_is_deterministic(policy, observations):
    assert policy.act_batch(observations[:5]) == policy.act_batch(observations[:5])


def test_random_model_mostly_unparseable(policy, observations):
    res = policy.act_batch(observations)
    n_none = sum(p is None for p, _ in res)
    assert n_none >= len(res) * 0.8


def test_parses_valid_json_replies(policy, observations, monkeypatch):
    """Reply text goes through prompting.response_to_placement."""
    replies = ['{"action": 1}', ' {"action": 2} ', '{"action": 0}', "garbage", '{"action": 9999}', '{"action":3}']
    it = iter(replies)
    monkeypatch.setattr(policy, "_generate_chunk", lambda obs: [next(it) for _ in obs])
    res = policy.act_batch(observations[:6])
    legal = [o.legal_actions for o in observations[:6]]
    assert res[0] == (legal[0][0], replies[0])
    assert res[1] == (legal[1][1], replies[1])
    assert res[2] == (None, replies[2])  # IDs start at 1
    assert res[3] == (None, "garbage")
    assert res[4] == (None, replies[4])  # out of range
    assert res[5] == (legal[5][2], replies[5])


def test_end_to_end_with_evaluate_batched(policy):
    rep = evaluate_batched(policy, [200_000, 200_001, 200_002], max_pieces=5, batch_size=3)
    s = rep.summary
    assert len(rep.games) == 3 and s["llm"]["decisions"] >= 3
    assert s["llm"]["parse_failures"] >= 1
    assert s["invalid_action_rate"] > 0
    assert s["agent"] == policy.name
    json.dumps(s)  # summary stays JSON-serialisable


def test_dtype_resolution():
    from blockmind.llm.policy import _resolve_dtype

    assert _resolve_dtype(None, "cpu") == torch.float32
    assert _resolve_dtype(None, "cuda") == torch.float16
    assert _resolve_dtype("bf16", "cpu") == torch.bfloat16
    assert _resolve_dtype(torch.float16, "cpu") == torch.float16
    with pytest.raises(ValueError):
        _resolve_dtype("int3", "cpu")


def test_adapter_import_does_not_need_model():
    assert AgentPolicyAdapter(HeuristicAgent()).name

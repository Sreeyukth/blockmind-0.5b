"""SFT data pipeline, label masking and a tiny CPU training run (docs/sft_spec.md section 3).

Only the Qwen2.5-0.5B-Instruct tokenizer (HF cache) is needed; the model is a tiny random Qwen2.
"""

import json

import pytest
import yaml

from blockmind.agents import HeuristicAgent
from blockmind.data.schema import DemoRecord
from blockmind.prompting import format_response
from blockmind.tetris import TetrisEnv
from blockmind.training import sft

TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


# --------------------------------------------------------------------------------------
# shared helpers (also imported by test_offline_eval.py)
# --------------------------------------------------------------------------------------


def make_records(n_games: int = 3, steps: int = 8, first_seed: int = 100) -> list[dict]:
    """Synthetic DemoRecord dicts: the heuristic teacher plays a few moves per game."""
    agent = HeuristicAgent()
    recs = []
    for g in range(n_games):
        seed = first_seed + g
        env = TetrisEnv()
        obs = env.reset(seed)
        for step in range(steps):
            scores = [-1e9 if s == float("-inf") else float(s) for s in agent.scores(obs)]
            best = max(range(len(scores)), key=lambda i: scores[i])  # first max, like act()
            recs.append(
                DemoRecord(
                    id=f"train-{seed}-{step}", split="train", seed=seed, step=step,
                    board=list(obs.board), current_piece=obs.current_piece, next_piece=obs.next_piece,
                    legal_actions=[[a.rotation, a.column] for a in obs.legal_actions],
                    teacher_action_index=best, teacher_scores=scores, explored=False,
                    teacher={"name": agent.name},
                ).to_json_dict()
            )
            res = env.step(obs.legal_actions[best])
            obs = res.observation
    return recs


def write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


@pytest.fixture(scope="session")
def tokenizer():
    return sft.load_tokenizer(TOKENIZER_NAME)


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory, tokenizer):
    """A randomly initialised 2-layer Qwen2 with the real vocabulary, saved with the tokenizer."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        tie_word_embeddings=True, pad_token_id=tokenizer.pad_token_id,
    )
    d = tmp_path_factory.mktemp("tiny_qwen")
    Qwen2ForCausalLM(cfg).save_pretrained(d)
    tokenizer.save_pretrained(d)
    return str(d)


@pytest.fixture(scope="session")
def records():
    return make_records()


# --------------------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------------------


def test_synthetic_records_are_sane(records):
    assert len(records) == 24
    assert all(len(r["teacher_scores"]) == len(r["legal_actions"]) for r in records)


def test_label_masking_is_exactly_reply_plus_end_token(tokenizer, records):
    for rec in records:
        item = sft.tokenize_record(tokenizer, rec)
        ids, labels = item["input_ids"], item["labels"]
        assert len(ids) == len(labels) == len(item["attention_mask"])
        kept = [t for t in labels if t != sft.IGNORE_INDEX]
        expected = format_response(rec["teacher_action_index"] + 1) + "<|im_end|>"
        assert tokenizer.decode(kept) == expected
        # labels are contiguous, at the end, and equal the input ids there
        first = next(i for i, t in enumerate(labels) if t != sft.IGNORE_INDEX)
        assert all(t == sft.IGNORE_INDEX for t in labels[:first])
        assert labels[first:] == ids[first:]
        assert ids[-1] == tokenizer.convert_tokens_to_ids("<|im_end|>")
        # the prompt part decodes to the generation prompt that inference uses
        prompt_text, _ = sft.render_prompt_and_full(tokenizer, rec)
        assert tokenizer.decode(ids[:first]) == prompt_text
        assert prompt_text.endswith("<|im_start|>assistant\n")


def test_collator_right_pads_and_masks(tokenizer, records):
    items = [sft.tokenize_record(tokenizer, r) for r in records[:3]]
    # make lengths differ deterministically
    items[1] = {k: v[:-3] for k, v in items[1].items()}
    batch = sft.RightPadCollator(tokenizer.pad_token_id)(items)
    width = max(len(i["input_ids"]) for i in items)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape == (3, width)
    for row, it in enumerate(items):
        n = len(it["input_ids"])
        assert batch["input_ids"][row, :n].tolist() == it["input_ids"]
        assert batch["attention_mask"][row, :n].sum().item() == n
        assert (batch["attention_mask"][row, n:] == 0).all()
        assert (batch["input_ids"][row, n:] == tokenizer.pad_token_id).all()
        assert (batch["labels"][row, n:] == sft.IGNORE_INDEX).all()  # right padding: pad never in loss
        assert batch["labels"][row, :n].tolist() == it["labels"]


def test_dataset_drops_overlong_records(tokenizer, records):
    ds = sft.SFTDataset(tokenizer, records[:4], max_length=50)
    assert len(ds) == 0 and ds.n_dropped == 4
    ds = sft.SFTDataset(tokenizer, records[:4], max_length=4096)
    assert len(ds) == 4 and ds.n_dropped == 0


def test_subsample_determinism(records):
    a = sft.subsample(records, 10, seed=7)
    b = sft.subsample(records, 10, seed=7)
    c = sft.subsample(records, 10, seed=8)
    assert a == b
    assert a != c
    assert len(a) == 10 and len({r["id"] for r in a}) == 10
    ids = [r["id"] for r in records]
    assert [r["id"] for r in a] == sorted((r["id"] for r in a), key=ids.index)  # file order kept
    assert sft.subsample(records, None, 0) == records
    assert sft.subsample(records, 10_000, 0) == records


def test_config_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"run_name": "x", "lr": 1e-3}))
    cfg = sft.load_config(p, ["lr=5e-4", "n_train=12", "gradient_checkpointing=true", "val_file=null"])
    assert cfg.run_name == "x" and cfg.lr == 5e-4 and cfg.n_train == 12
    assert cfg.gradient_checkpointing is True and cfg.val_file is None
    with pytest.raises(ValueError):
        sft.load_config(p, ["nope=1"])
    # shipped configs parse and follow the spec defaults
    main = sft.load_config("configs/sft.yaml")
    assert (main.lora_r, main.lora_alpha, main.lora_dropout) == (16, 32, 0.05)
    assert main.per_device_batch_size * main.grad_accum == 16 and main.max_length == 1024
    over = sft.load_config("configs/sft_overfit.yaml")
    assert over.n_train == 32 and over.max_steps == 80  # shrunk for a 16 GB Mac (D-013)


def _train(tmp_path, tiny_model_dir, records, **over):
    train = write_jsonl(tmp_path / "train.jsonl", records[:16])
    val = write_jsonl(tmp_path / "val.jsonl", records[16:])
    cfg = sft.SFTConfig(
        run_name="smoke", output_root=str(tmp_path / "runs"), model_name=tiny_model_dir,
        train_file=str(train), val_file=str(val), n_train=12, n_val_eval=6, max_steps=3,
        per_device_batch_size=2, grad_accum=2, logging_steps=1, eval_steps=2, save_steps=0,
        use_cpu=True, lr=1e-3,
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return sft.run_sft(cfg)


def test_three_step_training_run_writes_artefacts(tmp_path, tiny_model_dir, records):
    run = _train(tmp_path, tiny_model_dir, records)
    assert run == tmp_path / "runs" / "smoke"
    assert (run / "adapter" / "adapter_config.json").exists()
    assert list((run / "adapter").glob("adapter_model.*"))
    assert (run / "tokenizer" / "tokenizer_config.json").exists()

    resolved = yaml.safe_load((run / "resolved_config.yaml").read_text())
    assert resolved["lora_r"] == 16 and resolved["n_train_used"] == 12 and resolved["n_eval_used"] == 6
    assert resolved["total_steps"] == 3 and resolved["effective_batch_size"] == 4

    versions = json.loads((run / "versions.json").read_text())
    for k in ("python", "torch", "transformers", "peft", "accelerate", "cuda_device_name"):
        assert k in versions
    assert versions["transformers"].split(".")[0] == "5"
    assert versions["prompt_version"] == resolved["prompt_version"]

    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    train_rows = [r for r in rows if "loss" in r]
    eval_rows = [r for r in rows if "eval_loss" in r]
    assert len(train_rows) >= 3 and all(r["loss"] == r["loss"] for r in train_rows)  # finite, not NaN
    assert eval_rows and all(r["eval_loss"] > 0 for r in eval_rows)

    adapter_cfg = json.loads((run / "adapter" / "adapter_config.json").read_text())
    assert adapter_cfg["r"] == 16 and adapter_cfg["lora_alpha"] == 32
    assert set(adapter_cfg["target_modules"]) == {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    }


@pytest.mark.slow
def test_training_with_gradient_checkpointing_and_no_eval(tmp_path, tiny_model_dir, records):
    run = _train(tmp_path, tiny_model_dir, records, gradient_checkpointing=True, val_file=None)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert rows and not any("eval_loss" in r for r in rows)
    assert (run / "adapter" / "adapter_config.json").exists()


def test_reply_only_loss_matches_default_loss_and_gradients(tokenizer, tiny_model_dir, records):
    """D-016: logits only at reply positions give the same loss and LoRA-free gradients as HF's loss."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32)
    items = [sft.tokenize_record(tokenizer, r) for r in records[:5]]  # different lengths -> padding
    batch = sft.RightPadCollator(tokenizer.pad_token_id)(items)

    # mean over this batch vs the default (mean over shifted labels)
    ref = model(**batch).loss
    ref_grad = torch.autograd.grad(ref, model.lm_head.weight)[0]
    ours, out = sft.reply_only_loss(model, batch)
    our_grad = torch.autograd.grad(ours, model.lm_head.weight)[0]
    n_targets = int((batch["labels"][:, 1:] != sft.IGNORE_INDEX).sum())
    assert out.logits.shape == (n_targets, len(tokenizer)) or out.logits.shape[0] == n_targets
    assert torch.allclose(ours, ref, atol=1e-5)
    assert torch.allclose(our_grad, ref_grad, atol=1e-6)

    # gradient-accumulation normalisation: divide the sum by num_items_in_batch, as the default does
    ref_n = model(**batch, num_items_in_batch=torch.tensor(3 * n_targets)).loss
    ours_n, _ = sft.reply_only_loss(model, batch, num_items_in_batch=torch.tensor(3 * n_targets))
    assert torch.allclose(ours_n, ref_n, atol=1e-6)
    assert torch.allclose(ours_n * 3, ours, atol=1e-5)


def test_prompt_v2_tokenizes_with_reply_only_labels(tokenizer, records):
    """D-018: prompt-v2 records render, keep the prompt/full prefix property and label only the reply."""
    for rec in records[:6]:
        v1 = sft.tokenize_record(tokenizer, rec)
        v2 = sft.tokenize_record(tokenizer, rec, "prompt-v2")
        assert len(v2["input_ids"]) > len(v1["input_ids"])
        n1 = sum(l != sft.IGNORE_INDEX for l in v1["labels"])
        n2 = sum(l != sft.IGNORE_INDEX for l in v2["labels"])
        assert n1 == n2  # same reply tokens
        assert [l for l in v2["labels"] if l != sft.IGNORE_INDEX] == v2["input_ids"][-n2:]
    assert sft.load_config(None, ["prompt_version=prompt-v2"]).prompt_version == "prompt-v2"
    with pytest.raises(ValueError):
        sft.load_config(None, ["prompt_version=prompt-v3"])


def test_init_adapter_continues_from_existing_weights(tmp_path, tiny_model_dir, records):
    """init_adapter loads the given LoRA (trainable) instead of a fresh one, and training moves it (D-025)."""
    from safetensors.torch import load_file

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _train(tmp_path / "a", tiny_model_dir, records)
    w0 = load_file(next((first / "adapter").glob("adapter_model.*")))
    # a fresh LoRA starts with lora_B == 0; the loaded one has trained (non-zero) lora_B
    assert any(v.abs().sum() > 0 for k, v in w0.items() if "lora_B" in k)

    cfg = sft.SFTConfig(model_name=str(tiny_model_dir), init_adapter=str(first / "adapter"))
    tok = sft.load_tokenizer(str(tiny_model_dir))
    model, _ = sft.build_model(cfg, tok)
    loaded = {k: v for k, v in model.state_dict().items() if "lora_B" in k}
    assert loaded and all(p.requires_grad for n, p in model.named_parameters() if "lora_" in n)
    saved_b = {k: v for k, v in w0.items() if "lora_B" in k}
    for k, v in saved_b.items():
        match = [lv for lk, lv in loaded.items() if lk.replace(".default", "").endswith(k.split("base_model.model.", 1)[-1])]
        assert match and match[0].float().allclose(v.float())

    second = _train(tmp_path / "b", tiny_model_dir, records, init_adapter=str(first / "adapter"))
    w1 = load_file(next((second / "adapter").glob("adapter_model.*")))
    assert set(w1) == set(w0)
    assert any(not w1[k].allclose(w0[k]) for k in w0)


def test_versions_record_the_prompt_version_used():
    from blockmind.training.sft import collect_versions

    assert collect_versions("prompt-v2")["prompt_version"] == "prompt-v2"

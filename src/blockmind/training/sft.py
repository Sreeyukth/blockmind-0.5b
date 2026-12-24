"""LoRA supervised fine-tuning on teacher demonstrations (docs/sft_spec.md section 3).

Run:  uv run python -m blockmind.training.sft --config configs/sft.yaml [--override key=value ...]

Design notes
------------
* Trainer vs manual loop: the HF ``Trainer`` is used.  It gives gradient accumulation, AMP fp16
  with a GradScaler, cosine schedule, eval and checkpointing for free, and it worked on
  transformers 5.x for a LoRA-wrapped causal LM.  The base model is always loaded in fp32 (about
  2 GB for 0.5B), and on CUDA the Trainer's ``fp16=True`` turns on autocast.  Loading the model in
  fp16 and training LoRA weights in fp16 fails with "Attempting to unscale FP16 gradients".
* Label masking: the conversation is rendered to text twice with the tokenizer's chat template,
  once as a prompt (``add_generation_prompt=True``) and once with the assistant reply.  The prompt
  text must be a string prefix of the full text (asserted).  The two texts are tokenized separately
  and the prompt token ids must be a prefix of the full ids (asserted), which fixes the boundary.
  Qwen's template ends a turn with ``<|im_end|>\\n``; the loss covers the reply and ``<|im_end|>``
  but not the trailing newline (it is cut off the sequence).
  This avoids ``apply_chat_template(tokenize=True)``, whose return type changed to a BatchEncoding
  in transformers 5.x.
* Reply-only logits (decisions.md D-016): the default causal-LM loss projects every position onto
  the 152k vocabulary and upcasts to fp32 (about 1.6 GB per batch of 4 x 650 tokens, plus its
  gradient), which ran a 15 GB T4 out of memory.  ``ReplyOnlyLossTrainer`` passes a boolean
  ``logits_to_keep`` mask so the model computes logits only at the positions that predict a reply
  token (about 9 per example).  The loss value is identical to the default one.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

from blockmind.data.schema import record_to_observation
from blockmind.prompting import PROMPT_VERSION, PROMPT_VERSIONS, build_messages

IGNORE_INDEX = -100
END_OF_TURN = "<|im_end|>"  # Qwen2.5 chat template end-of-turn token


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------


@dataclass
class SFTConfig:
    run_name: str = "sft"
    output_root: str = "runs"
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    model_revision: str | None = None
    tokenizer_name: str | None = None  # defaults to model_name
    train_file: str = "data/processed/train.jsonl"
    val_file: str | None = "data/processed/val.jsonl"
    n_train: int | None = None  # None or >= len(file): use everything
    n_val_eval: int | None = 500
    subsample_seed: int = 0
    seed: int = 0
    prompt_version: str = PROMPT_VERSION  # prompt-v1 | prompt-v2 (decisions.md D-018)
    max_length: int = 1024
    epochs: float = 1.0
    max_steps: int = -1  # > 0 overrides epochs
    lr: float = 2e-4
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    per_device_batch_size: int = 4
    grad_accum: int = 4  # effective batch = per_device_batch_size * grad_accum (16 by default)
    per_device_eval_batch_size: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    gradient_checkpointing: bool = False
    # Continue training an existing LoRA adapter instead of starting a fresh one (D-025). Its own
    # LoRA settings (r, alpha, targets) are used; the lora_* fields above are then ignored.
    init_adapter: str | None = None
    attn_implementation: str = "sdpa"
    logging_steps: int = 10
    eval_steps: int = 200  # <= 0 disables periodic eval (final eval still runs if val_file is set)
    save_steps: int = 500  # <= 0 disables intermediate checkpoints
    use_cpu: bool = False  # force CPU even when CUDA/MPS exist
    dataloader_num_workers: int = 0


def load_config(path: str | os.PathLike | None, overrides: Sequence[str] = ()) -> SFTConfig:
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        k, v = item.split("=", 1)
        raw[k.strip()] = yaml.safe_load(v)
    known = {f.name for f in dataclasses.fields(SFTConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    types = {f.name: f.type for f in dataclasses.fields(SFTConfig)}
    for k, v in raw.items():
        # YAML 1.1 (PyYAML) reads "5e-4" as a string; coerce numbers for float fields.
        if types[k] == "float" and isinstance(v, (str, int)) and not isinstance(v, bool):
            raw[k] = float(v)
    cfg = SFTConfig(**raw)
    if cfg.prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt_version {cfg.prompt_version!r}")
    return cfg


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------


def load_jsonl(path: str | os.PathLike) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def subsample(records: list[dict], n: int | None, seed: int) -> list[dict]:
    """Deterministic subsample of n records, kept in file order. n None or >= len returns all."""
    if n is None or n >= len(records):
        return list(records)
    idx = sorted(random.Random(seed).sample(range(len(records)), n))
    return [records[i] for i in idx]


def render_prompt_and_full(tokenizer, rec: dict, version: str = PROMPT_VERSION) -> tuple[str, str]:
    """Chat-template text of (prompt incl. generation prompt, full conversation cut after <|im_end|>)."""
    obs = record_to_observation(rec)
    action_id = rec["teacher_action_index"] + 1
    prompt_text = tokenizer.apply_chat_template(
        build_messages(obs, version=version), tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(build_messages(obs, action_id, version), tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template: prompt text is not a prefix of the full conversation text")
    cut = full_text.rfind(END_OF_TURN)
    if cut < len(prompt_text):
        raise ValueError(f"no {END_OF_TURN} after the assistant reply in the templated text")
    return prompt_text, full_text[: cut + len(END_OF_TURN)]


def tokenize_record(tokenizer, rec: dict, version: str = PROMPT_VERSION) -> dict[str, list[int]]:
    """input_ids / attention_mask / labels with loss only on the reply tokens plus <|im_end|>."""
    prompt_text, full_text = render_prompt_and_full(tokenizer, rec, version)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("tokenized prompt is not a prefix of the tokenized conversation")
    if len(full_ids) == len(prompt_ids):
        raise ValueError("assistant reply produced no tokens")
    labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


class SFTDataset:
    """Pre-tokenized dataset. Records longer than max_length are dropped (never truncated, since
    truncation would cut the reply); the count is kept in ``n_dropped``."""

    def __init__(self, tokenizer, records: Sequence[dict], max_length: int, version: str = PROMPT_VERSION) -> None:
        self.items: list[dict[str, list[int]]] = []
        self.n_dropped = 0
        for rec in records:
            item = tokenize_record(tokenizer, rec, version)
            if len(item["input_ids"]) > max_length:
                self.n_dropped += 1
                continue
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, list[int]]:
        return self.items[i]


@dataclass
class RightPadCollator:
    pad_token_id: int

    def __call__(self, batch: Sequence[dict]) -> dict:
        import torch

        width = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), width), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        labels = torch.full((len(batch), width), IGNORE_INDEX, dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            mask[i, :n] = 1
            labels[i, :n] = torch.tensor(b["labels"])
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


# --------------------------------------------------------------------------------------
# model / training
# --------------------------------------------------------------------------------------


def collect_versions(prompt_version: str = PROMPT_VERSION) -> dict:
    import accelerate
    import peft
    import torch
    import transformers

    cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "accelerate": accelerate.__version__,
        "cuda_available": cuda,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda else None,
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "prompt_version": prompt_version,
    }


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def build_model(cfg: SFTConfig, tokenizer):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        revision=cfg.model_revision,
        dtype=torch.float32,  # fp16 comes from autocast (Trainer fp16=True), never from the weights
        attn_implementation=cfg.attn_implementation,
    )
    commit = getattr(model.config, "_commit_hash", None)
    model.config.pad_token_id = tokenizer.pad_token_id
    if cfg.gradient_checkpointing:
        model.config.use_cache = False
        model.enable_input_require_grads()  # needed so checkpointed LoRA layers get gradients
    if cfg.init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, cfg.init_adapter, is_trainable=True)
        return model, commit
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    return model, commit


def _make_log_callback(path: Path):
    from transformers import TrainerCallback

    class JsonlLog(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            row = {"step": state.global_step, "epoch": state.epoch}
            row.update({k: v for k, v in logs.items() if isinstance(v, (int, float))})
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")

    return JsonlLog()


def reply_only_loss(model, inputs: dict, num_items_in_batch=None):
    """Causal-LM cross-entropy over the labelled positions only; returns (loss, model outputs).

    Position p predicts token p+1, so logits are kept where ``labels[:, p+1] != IGNORE_INDEX``.
    The flattened logits (row-major over batch, then position) line up with
    ``labels[:, 1:][mask]``.  With ``num_items_in_batch`` (the Trainer's count of shifted labels
    over all gradient-accumulation micro-batches) the summed loss is divided by it, matching the
    default loss; without it, the mean over this batch is returned.
    """
    import torch
    import torch.nn.functional as F

    labels = inputs["labels"]
    target_mask = labels[:, 1:] != IGNORE_INDEX
    keep = torch.zeros_like(labels, dtype=torch.bool)
    keep[:, :-1] = target_mask
    outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], logits_to_keep=keep)
    logits = outputs.logits.float()
    targets = labels[:, 1:][target_mask]
    if logits.shape[0] != targets.shape[0]:
        raise RuntimeError(f"kept {logits.shape[0]} logits for {targets.shape[0]} targets")
    loss = F.cross_entropy(logits, targets, reduction="sum")
    denom = num_items_in_batch if num_items_in_batch is not None else max(1, targets.numel())
    if torch.is_tensor(denom):
        denom = denom.to(loss.device)
    return loss / denom, outputs


def _make_trainer_class():
    from transformers import Trainer

    class ReplyOnlyLossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, outputs = reply_only_loss(model, inputs, num_items_in_batch)
            return (loss, outputs) if return_outputs else loss

    return ReplyOnlyLossTrainer


def run_sft(cfg: SFTConfig) -> Path:
    import torch
    from transformers import TrainingArguments, set_seed

    run_dir = Path(cfg.output_root) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("")

    set_seed(cfg.seed)
    tokenizer = load_tokenizer(cfg.tokenizer_name or cfg.model_name)

    train_recs = subsample(load_jsonl(cfg.train_file), cfg.n_train, cfg.subsample_seed)
    train_ds = SFTDataset(tokenizer, train_recs, cfg.max_length, cfg.prompt_version)
    if train_ds.n_dropped:
        print(f"warning: dropped {train_ds.n_dropped} train records longer than max_length={cfg.max_length}")
    eval_ds = None
    if cfg.val_file:
        val_recs = subsample(load_jsonl(cfg.val_file), cfg.n_val_eval, cfg.subsample_seed)
        eval_ds = SFTDataset(tokenizer, val_recs, cfg.max_length, cfg.prompt_version)

    model, commit = build_model(cfg, tokenizer)

    eff_batch = cfg.per_device_batch_size * cfg.grad_accum
    steps_per_epoch = max(1, math.ceil(len(train_ds) / eff_batch))
    total_steps = cfg.max_steps if cfg.max_steps > 0 else max(1, math.ceil(steps_per_epoch * cfg.epochs))
    # transformers 5.x dropped TrainingArguments.warmup_ratio; compute warmup steps ourselves.
    warmup_steps = max(1, round(cfg.warmup_ratio * total_steps)) if cfg.warmup_ratio > 0 else 0

    use_fp16 = torch.cuda.is_available() and not cfg.use_cpu
    do_eval_during = eval_ds is not None and cfg.eval_steps > 0
    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        per_device_train_batch_size=cfg.per_device_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        lr_scheduler_type=cfg.lr_scheduler,
        warmup_steps=warmup_steps,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        num_train_epochs=cfg.epochs,
        max_steps=cfg.max_steps,
        logging_steps=cfg.logging_steps,
        logging_first_step=True,
        eval_strategy="steps" if do_eval_during else "no",
        eval_steps=cfg.eval_steps if do_eval_during else None,
        save_strategy="steps" if cfg.save_steps > 0 else "no",
        save_steps=cfg.save_steps if cfg.save_steps > 0 else 500,
        save_total_limit=2,
        save_only_model=True,
        fp16=use_fp16,
        use_cpu=cfg.use_cpu,
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if cfg.gradient_checkpointing else None,
        dataloader_num_workers=cfg.dataloader_num_workers,
        dataloader_pin_memory=False,
        remove_unused_columns=False,  # our dataset yields plain dicts the collator understands
        prediction_loss_only=True,  # eval needs eval_loss only; logits are reply positions, not (B, T, V)
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
        disable_tqdm=True,
    )
    trainer = _make_trainer_class()(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=RightPadCollator(tokenizer.pad_token_id),
        processing_class=tokenizer,
        callbacks=[_make_log_callback(metrics_path)],
    )

    resolved = dataclasses.asdict(cfg)
    resolved.update(
        {
            "model_commit_hash": commit,
            "n_train_used": len(train_ds),
            "n_train_dropped_too_long": train_ds.n_dropped,
            "n_eval_used": len(eval_ds) if eval_ds is not None else 0,
            "effective_batch_size": eff_batch,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "fp16_autocast": use_fp16,
            "prompt_version": cfg.prompt_version,
        }
    )
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    (run_dir / "versions.json").write_text(json.dumps(collect_versions(cfg.prompt_version), indent=2) + "\n")

    trainer.train()
    if torch.cuda.is_available() and not cfg.use_cpu:
        peak = {"max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "max_memory_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)}
        (run_dir / "gpu_peak_memory.json").write_text(json.dumps(peak) + "\n")
        print("gpu peak memory:", peak)
    if eval_ds is not None:
        trainer.evaluate()  # final eval, logged through the callback as eval_loss

    model.save_pretrained(run_dir / "adapter")
    tokenizer.save_pretrained(run_dir / "tokenizer")
    return run_dir


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="LoRA SFT on Tetris teacher demonstrations")
    p.add_argument("--config", required=True)
    p.add_argument("--override", nargs="*", default=[], help="key=value pairs (YAML-parsed values)")
    ns = p.parse_args(argv)
    cfg = load_config(ns.config, ns.override)
    run_dir = run_sft(cfg)
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()

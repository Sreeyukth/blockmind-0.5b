"""Offline evaluation of a model (+ optional LoRA adapter) against teacher labels on a JSONL split.

    uv run python -m blockmind.training.offline_eval --model Qwen/Qwen2.5-0.5B-Instruct \\
        --adapter runs/sft_main/adapter --data data/processed/val.jsonl --n 500 --out runs/sft_main/offline_val.json

Metrics (docs/sft_spec.md section 4). Teacher match is never evidence of stronger play on its own;
always report it next to game performance.

* exact_match: reply is a valid action equal to the teacher's choice (invalid replies count as misses).
* parse_success_rate: the reply is well formed (one JSON object, one integer "action" >= 1),
  whatever the number.  out_of_range_rate: well formed but outside 1..len(legal_actions).
* invalid_rate: parse failure or out of range, i.e. what the game evaluator treats as an invalid action.
  invalid_rate = 1 - parse_success_rate + out_of_range_rate.
* regret: teacher best score minus the teacher score of the chosen action, over valid replies only.
  teacher_scores holds -1e9 for top-out moves; a chosen -1e9 is counted in topout_choice_count and
  left out of the regret mean (as are records whose best score is itself -1e9).
* best_score_rate: valid reply whose teacher score ties the best (regret 0). Teacher ties make this
  at least exact_match.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable, Sequence

from blockmind.data.schema import record_to_observation
from blockmind.prompting import PROMPT_VERSION, build_messages, parse_response
from blockmind.training.sft import load_jsonl, subsample

TOPOUT_SCORE = -1e9
_ANY_N = 10**9  # parse_response with a huge n_actions only checks the syntax

# A generator maps a batch of DemoRecord dicts to one raw reply string per record.
Generator = Callable[[Sequence[dict]], "list[str]"]


def score_reply(rec: dict, text: str) -> dict:
    """Per-record outcome of one raw reply."""
    n_actions = len(rec["legal_actions"])
    well_formed = parse_response(text, _ANY_N) is not None
    action = parse_response(text, n_actions)  # 1-based, None if malformed or out of range
    scores = rec["teacher_scores"]
    out = {
        "id": rec.get("id"),
        "piece": rec["current_piece"],
        "well_formed": well_formed,
        "valid": action is not None,
        "exact": action is not None and action == rec["teacher_action_index"] + 1,
        "chosen_score": None,
        "regret": None,
        "topout_choice": False,
        "best_tie": False,
    }
    if action is None:
        return out
    chosen = scores[action - 1]
    best = max(scores)
    out["chosen_score"] = chosen
    if chosen <= TOPOUT_SCORE or best <= TOPOUT_SCORE:
        out["topout_choice"] = chosen <= TOPOUT_SCORE
        return out
    out["regret"] = best - chosen
    out["best_tie"] = math.isclose(chosen, best, rel_tol=0.0, abs_tol=1e-12)
    return out


def compute_metrics(records: Sequence[dict], texts: Sequence[str], n_samples: int = 5) -> dict:
    if len(records) != len(texts):
        raise ValueError("records and texts differ in length")
    rows = [score_reply(r, t) for r, t in zip(records, texts)]
    n = len(rows)

    def rate(k: int, d: int = n) -> float | None:
        return k / d if d else None

    valid = [r for r in rows if r["valid"]]
    regrets = [r["regret"] for r in rows if r["regret"] is not None]
    per_piece: dict[str, dict] = {}
    for piece in sorted({r["piece"] for r in rows}):
        sub = [r for r in rows if r["piece"] == piece]
        per_piece[piece] = {
            "n": len(sub),
            "exact_match": rate(sum(r["exact"] for r in sub), len(sub)),
            "invalid_rate": rate(sum(not r["valid"] for r in sub), len(sub)),
        }
    bad = [
        {"id": r["id"], "reply": t}
        for r, t in zip(rows, texts)
        if not r["valid"]
    ][:n_samples]
    return {
        "n": n,
        "exact_match": rate(sum(r["exact"] for r in rows)),
        "parse_success_rate": rate(sum(r["well_formed"] for r in rows)),
        "out_of_range_rate": rate(sum(r["well_formed"] and not r["valid"] for r in rows)),
        "invalid_rate": rate(n - len(valid)),
        "mean_regret": sum(regrets) / len(regrets) if regrets else None,
        "n_regret": len(regrets),
        "best_score_rate": rate(sum(r["best_tie"] for r in rows)),
        "topout_choice_count": sum(r["topout_choice"] for r in rows),
        "topout_choice_rate": rate(sum(r["topout_choice"] for r in rows)),
        "per_piece": per_piece,
        "sample_invalid_replies": bad,
    }


def evaluate_records(records: Sequence[dict], generate: Generator, batch_size: int = 16) -> dict:
    texts: list[str] = []
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        out = list(generate(batch))
        if len(out) != len(batch):
            raise ValueError("generator returned a different number of replies than records")
        texts.extend(out)
    return compute_metrics(records, texts)


# --------------------------------------------------------------------------------------
# HF generation
# --------------------------------------------------------------------------------------


def pick_device(device: str | None = None) -> str:
    import torch

    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model_and_tokenizer(model_name: str, adapter: str | None = None, device: str | None = None,
                             tokenizer_name: str | None = None, base_adapter: str | None = None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device(device)
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(tokenizer_name or model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, attn_implementation="sdpa")
    if base_adapter:
        # merge the base (e.g. SFT) adapter first; `adapter` is then applied on the merged model
        model = PeftModel.from_pretrained(model, base_adapter).merge_and_unload()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.to(device).eval()
    return model, tok, device


class HFGenerator:
    """Greedy batched generation with left padding. Prompts come from blockmind.prompting."""

    def __init__(self, model, tokenizer, device: str, max_new_tokens: int = 12,
                 prompt_version: str = PROMPT_VERSION) -> None:
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.prompt_version = prompt_version
        self.max_new_tokens = max_new_tokens
        tokenizer.padding_side = "left"

    def __call__(self, records: Sequence[dict]) -> list[str]:
        import torch

        tok = self.tokenizer
        prompts = [
            tok.apply_chat_template(
                build_messages(record_to_observation(r), version=self.prompt_version), tokenize=False,
                add_generation_prompt=True
            )
            for r in records
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                do_sample=False,
                # Pure greedy: Qwen's generation_config sets repetition_penalty=1.05 (applied even
                # without sampling) plus temperature/top_p/top_k; neutralise them all.
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        new = out[:, enc["input_ids"].shape[1]:]
        return tok.batch_decode(new, skip_special_tokens=True)


def run_offline_eval(model: str, data: str, adapter: str | None = None, n: int | None = None,
                     batch_size: int = 16, subsample_seed: int = 0, device: str | None = None,
                     max_new_tokens: int = 12, tokenizer_name: str | None = None,
                     prompt_version: str = PROMPT_VERSION, base_adapter: str | None = None) -> dict:
    records = subsample(load_jsonl(data), n, subsample_seed)
    mdl, tok, dev = load_model_and_tokenizer(model, adapter, device, tokenizer_name, base_adapter)
    gen = HFGenerator(mdl, tok, dev, max_new_tokens, prompt_version)
    result = evaluate_records(records, gen, batch_size)
    result["config"] = {
        "model": model, "adapter": adapter, "base_adapter": base_adapter, "data": data, "n_requested": n,
        "subsample_seed": subsample_seed, "batch_size": batch_size, "device": dev,
        "max_new_tokens": max_new_tokens, "prompt_version": prompt_version,
    }
    return result


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Offline teacher-match evaluation")
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--base-adapter", default=None,
                   help="adapter merged into the base model first; --adapter is applied on top of it")
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=None, help="seeded subsample size (default: all)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out", required=True)
    p.add_argument("--subsample-seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    p.add_argument("--max-new-tokens", type=int, default=12)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--prompt-version", default=PROMPT_VERSION)
    ns = p.parse_args(argv)
    result = run_offline_eval(ns.model, ns.data, ns.adapter, ns.n, ns.batch_size, ns.subsample_seed,
                              ns.device, ns.max_new_tokens, ns.tokenizer, ns.prompt_version, ns.base_adapter)
    out = Path(ns.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("per_piece", "sample_invalid_replies", "config")}, indent=2))


if __name__ == "__main__":
    main()

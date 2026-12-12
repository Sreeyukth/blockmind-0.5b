"""Batch policies for lockstep evaluation (docs/sft_spec.md section 4).

A `BatchPolicy` maps a list of observations to a list of `(placement | None, raw_reply)`
pairs. `None` means the reply could not be turned into a legal-looking placement and counts
as an invalid action in `evaluate_batched`.

A BatchPolicy has no per-game `reset(seed)`: the LLM is stateless, and one `act_batch` call
mixes observations from many different games. Agents that need `reset` (e.g. RandomAgent)
therefore cannot be wrapped faithfully by `AgentPolicyAdapter`.
"""

from __future__ import annotations

import os
from typing import Any, Protocol, runtime_checkable

from blockmind.agents.base import Agent
from blockmind.prompting import PROMPT_VERSION, build_messages, response_to_placement
from blockmind.tetris import Observation, Placement

_RESULT = tuple[Placement | None, str]


@runtime_checkable
class BatchPolicy(Protocol):
    name: str

    def act_batch(self, observations: list[Observation]) -> list[_RESULT]: ...


class AgentPolicyAdapter:
    """Wrap a per-observation `Agent` as a `BatchPolicy` (used for parity tests).

    `agent.reset` is never called. An exception from `agent.act` becomes `(None, "<error: ...>")`,
    which mirrors `evaluate()` treating a raising agent as an invalid action.
    """

    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.name = agent.name

    def act_batch(self, observations: list[Observation]) -> list[_RESULT]:
        out: list[_RESULT] = []
        for obs in observations:
            try:
                out.append((self.agent.act(obs), f"<{self.name}>"))
            except Exception as e:  # noqa: BLE001 - same semantics as play_game
                out.append((None, f"<error: {type(e).__name__}: {e}>"))
        return out


def _resolve_dtype(dtype: Any, device: str):
    import torch

    if dtype is None:
        return torch.float16 if device == "cuda" else torch.float32
    if isinstance(dtype, str):
        key = dtype.lower().removeprefix("torch.")
        table = {
            "fp16": torch.float16, "float16": torch.float16, "half": torch.float16,
            "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
            "fp32": torch.float32, "float32": torch.float32, "float": torch.float32,
        }  # fmt: skip
        if key not in table:
            raise ValueError(f"unknown dtype {dtype!r}")
        return table[key]
    return dtype


def _resolve_device(device: str | None) -> str:
    import torch

    if device is not None:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _chat_text(tokenizer, obs: Observation, prompt_version: str = PROMPT_VERSION) -> str:
    """Prompt text for one observation, robust to transformers 4.x/5.x return types."""
    out = tokenizer.apply_chat_template(build_messages(obs, version=prompt_version), add_generation_prompt=True,
                                        tokenize=False)
    # tokenize=False returns str, but some versions wrap a single conversation in a list
    # or return a mapping; normalise to str.
    if isinstance(out, dict) or hasattr(out, "keys"):
        out = out["text"] if "text" in out else next(iter(out.values()))
    if isinstance(out, (list, tuple)):
        if len(out) != 1:
            raise TypeError(f"unexpected apply_chat_template result of length {len(out)}")
        out = out[0]
    if not isinstance(out, str):
        raise TypeError(f"unexpected apply_chat_template result type {type(out)}")
    return out


class HFPolicy:
    """Greedy Hugging Face causal-LM policy (optionally with a PEFT/LoRA adapter).

    `batch_size=None` picks 64 on CUDA and 16 on MPS/CPU; longer observation lists are chunked.
    Decoding is greedy with the generation-config sampling knobs and repetition penalty
    overridden to neutral values (Qwen's default generation config sets repetition_penalty=1.05,
    which would make decoding differ from the SFT objective).

    `base_adapter_path` (optional) is merged into the base weights before `adapter_path` is applied,
    reproducing a two-stage stack (SFT adapter merged, then a second adapter trained on top).
    """

    def __init__(
        self,
        model_name_or_path: str,
        adapter_path: str | None = None,
        device: str | None = None,
        dtype: Any = None,
        max_new_tokens: int = 12,
        batch_size: int | None = None,
        merge_adapter: bool = False,
        prompt_version: str = PROMPT_VERSION,
        base_adapter_path: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(dtype, self.device)
        self.max_new_tokens = max_new_tokens
        self.prompt_version = prompt_version
        self.batch_size = batch_size or (64 if self.device == "cuda" else 16)

        tok = AutoTokenizer.from_pretrained(model_name_or_path)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.tokenizer = tok

        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=self.dtype)
        if base_adapter_path is not None:
            # Stacked policy: the base (e.g. SFT) adapter is merged into the weights first, then the
            # second adapter (e.g. GRPO, trained on the merged model) is applied on top.
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, base_adapter_path)
            model = model.merge_and_unload()
        if adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
            if merge_adapter:
                model = model.merge_and_unload()
        model.to(self.device)
        model.eval()
        self.model = model
        self._torch = torch

        self.name = f"hf:{model_name_or_path}"
        if base_adapter_path is not None:
            self.name += f"+sft:{os.path.basename(os.path.normpath(base_adapter_path))}"
        if adapter_path is not None:
            self.name += f"+lora:{os.path.basename(os.path.normpath(adapter_path))}"

    def _generate_chunk(self, observations: list[Observation]) -> list[str]:
        torch = self._torch
        tok = self.tokenizer
        prompts = [_chat_text(tok, o, self.prompt_version) for o in observations]
        # The chat template already contains the special tokens; do not add more.
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                pad_token_id=tok.pad_token_id,
            )
        new_tokens = out[:, enc["input_ids"].shape[1] :]
        return tok.batch_decode(new_tokens, skip_special_tokens=True)

    def act_batch(self, observations: list[Observation]) -> list[_RESULT]:
        results: list[_RESULT] = []
        for i in range(0, len(observations), self.batch_size):
            chunk = observations[i : i + self.batch_size]
            texts = self._generate_chunk(chunk)
            results.extend((response_to_placement(t, o), t) for t, o in zip(texts, chunk))
        return results

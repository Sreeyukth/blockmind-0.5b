"""GRPO on top of the SFT policy (docs/grpo_spec.md).

Run:  python -m blockmind.rl.grpo --config configs/grpo.yaml [--override key=value ...]

One GRPO step:
  1. take ``states_per_step`` game-state snapshots (cloned envs; see ``rollout.make_state_pool``);
  2. sample ``group_size`` replies per state from the current policy (temperature sampling);
  3. parse each reply; a valid action is scored by a short fixed-horizon rollout from a clone of the
     same snapshot (identical future pieces for every candidate of a state); invalid replies get
     ``-invalid_penalty``;
  4. group-relative advantages A = (r - mean_group) / (std_group + eps); groups whose rewards are all
     equal carry no signal and are skipped;
  5. policy-gradient loss on the reply tokens with a k3 KL penalty to the reference policy
     (one optimisation step per batch of samples, so the importance ratio is 1 and no clipping is needed).

Model layout: base weights + SFT LoRA merged into them (= the SFT policy, which is the reference),
plus a fresh LoRA that GRPO trains.  ``model.disable_adapter()`` gives the reference exactly.  Only the
fresh LoRA is saved; evaluation loads base -> merge SFT adapter -> apply GRPO adapter
(``--base-adapter`` / ``--adapter`` in eval_llm and offline_eval).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

from blockmind.prompting import PROMPT_VERSIONS, build_messages, response_to_placement
from blockmind.rl.rollout import RewardConfig, continuation_agent, make_state_pool, reward_from_components, rollout_components


@dataclass
class GRPOConfig:
    run_name: str = "grpo"
    output_root: str = "runs"
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    sft_adapter: str | None = None  # merged into the base weights; this is the reference policy
    prompt_version: str = "prompt-v2"
    tuning_file: str = "results/m2/tuning_summary.json"  # tuned heuristic weights (reward + behaviour policy)
    # state pool (DATA_TRAIN_SEEDS slice reserved for RL, D-021)
    seed_start: int = 1_500_000
    n_seeds: int = 200
    state_max_pieces: int = 300
    state_every: int = 7
    state_epsilon: float = 0.05
    # held-out states for the reward metric (a different slice of DATA_TRAIN_SEEDS)
    eval_seed_start: int = 1_600_000
    n_eval_seeds: int = 8
    n_eval_states: int = 64
    # optimisation
    steps: int = 100
    states_per_step: int = 4
    group_size: int = 8
    temperature: float = 1.0
    max_new_tokens: int = 12
    lr: float = 2e-5
    beta: float = 0.04  # KL coefficient
    scale_rewards: bool = False  # True: divide by the group std (amplifies tiny reward gaps, D-021)
    max_grad_norm: float = 1.0
    micro_batch: int = 4  # sequences per forward/backward pass
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    gradient_checkpointing: bool = False
    # reward (rollout.RewardConfig)
    horizon: int = 3
    continuation: str = "1ply"
    line_term: str = "lines"
    terminal_coef: float = 1.0
    top_out_penalty: float = 20.0
    invalid_penalty: float = 20.0
    # bookkeeping
    seed: int = 0
    log_samples: int = 4  # completions per step written to the log
    eval_every: int = 50  # <= 0: only at start and end
    save_every: int = 50  # <= 0: only at the end
    use_cpu: bool = False

    def reward_config(self) -> RewardConfig:
        return RewardConfig(horizon=self.horizon, continuation=self.continuation, line_term=self.line_term,
                            terminal_coef=self.terminal_coef, top_out_penalty=self.top_out_penalty,
                            invalid_penalty=self.invalid_penalty)


def load_config(path: str | None, overrides: Sequence[str] = ()) -> GRPOConfig:
    raw: dict[str, Any] = {}
    if path:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    for item in overrides:
        k, v = item.split("=", 1)
        raw[k.strip()] = yaml.safe_load(v)
    known = {f.name: f.type for f in dataclasses.fields(GRPOConfig)}
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    for k, v in raw.items():
        if known[k] == "float" and isinstance(v, (str, int)) and not isinstance(v, bool):
            raw[k] = float(v)
    cfg = GRPOConfig(**raw)
    if cfg.prompt_version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt_version {cfg.prompt_version!r}")
    return cfg


# --------------------------------------------------------------------------------------
# pure helpers (unit-tested)
# --------------------------------------------------------------------------------------


def group_advantages(rewards: Sequence[float], group_size: int, scale: bool = True, eps: float = 1e-4) -> list[float]:
    """Group-relative advantages; a group whose rewards are all equal gets zeros."""
    if len(rewards) % group_size:
        raise ValueError("rewards must be a whole number of groups")
    out: list[float] = []
    for g in range(0, len(rewards), group_size):
        r = rewards[g:g + group_size]
        mean = sum(r) / len(r)
        std = math.sqrt(sum((x - mean) ** 2 for x in r) / len(r))
        if std < 1e-8:
            out.extend([0.0] * len(r))
        else:
            out.extend([(x - mean) / (std + eps) if scale else (x - mean) for x in r])
    return out


def trim_completion(ids: Sequence[int], eos_ids: set[int], pad_id: int) -> list[int]:
    """Generated ids up to and including the first end-of-turn token (padding after it removed)."""
    out = []
    for t in ids:
        out.append(int(t))
        if t in eos_ids:
            break
    while out and out[-1] == pad_id and pad_id not in eos_ids:
        out.pop()
    return out


def grpo_token_loss(logp, ref_logp, advantages, beta: float):
    """Per-token GRPO loss with ratio exp(logp - logp.detach()) (= 1, gradient of logp) and k3 KL.

    logp, ref_logp: (N,) log-probs of the sampled tokens; advantages: (N,) per-token advantage.
    Returns (loss_per_token, kl_per_token)."""
    import torch

    ratio = torch.exp(logp - logp.detach())
    d = ref_logp - logp
    kl = torch.exp(d) - d - 1.0
    return -(ratio * advantages) + beta * kl, kl


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------


def build_policy(cfg: GRPOConfig):
    """Base + merged SFT adapter + fresh trainable LoRA.  Returns (model, tokenizer, device)."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if cfg.use_cpu:
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=torch.float32, attn_implementation="sdpa")
    if cfg.sft_adapter:
        model = PeftModel.from_pretrained(model, cfg.sft_adapter).merge_and_unload()
    model.config.pad_token_id = tok.pad_token_id
    if cfg.gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=list(cfg.lora_target_modules), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.to(device)
    return model, tok, device


def _autocast(device: str):
    import contextlib

    import torch

    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def prompt_texts(tok, observations, version: str) -> list[str]:
    return [tok.apply_chat_template(build_messages(o, version=version), tokenize=False, add_generation_prompt=True)
            for o in observations]


def sample_completions(model, tok, prompts: list[str], group_size: int, temperature: float,
                       max_new_tokens: int, device: str, generator_seed: int):
    """Returns (prompt_ids per prompt, completion ids per sample, texts per sample); samples are
    grouped: sample j of prompt i is at index i * group_size + j."""
    import torch

    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    prompt_ids = [ids[m.bool()].tolist() for ids, m in zip(enc["input_ids"], enc["attention_mask"])]
    enc = {k: v.to(device) for k, v in enc.items()}
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.convert_tokens_to_ids("<|im_end|>")}
    torch.manual_seed(generator_seed)
    model.eval()
    with torch.no_grad(), _autocast(device):
        out = model.generate(**enc, do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                             repetition_penalty=1.0, max_new_tokens=max_new_tokens, use_cache=True,
                             num_return_sequences=group_size, pad_token_id=tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:].tolist()
    del out, enc
    if device == "cuda":
        torch.cuda.empty_cache()  # release generation buffers before the training forward (D-022)
    comps = [trim_completion(g, eos_ids, tok.pad_token_id) for g in gen]
    texts = tok.batch_decode(comps, skip_special_tokens=True)
    return prompt_ids, comps, texts


def completion_logprobs(model, prompt_ids: list[list[int]], comp_ids: list[list[int]], device: str):
    """Log-probs of each completion's tokens given its prompt: list of 1-D tensors.
    Logits are computed only at the positions that predict completion tokens (D-016)."""
    import torch

    seqs = [p + c for p, c in zip(prompt_ids, comp_ids)]
    width = max(len(s) for s in seqs)
    pad = 0
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    keep = torch.zeros((len(seqs), width), dtype=torch.bool)
    targets = []
    for i, (p, c) in enumerate(zip(prompt_ids, comp_ids)):
        s = p + c
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
        keep[i, len(p) - 1:len(s) - 1] = True  # position t predicts token t+1
        targets.extend(c)
    ids, mask, keep = ids.to(device), mask.to(device), keep.to(device)
    with _autocast(device):
        out = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep)
    logits = out.logits.float()
    tgt = torch.tensor(targets, device=device)
    lp = torch.log_softmax(logits, dim=-1).gather(1, tgt[:, None]).squeeze(1)
    return list(torch.split(lp, [len(c) for c in comp_ids]))


# --------------------------------------------------------------------------------------
# training loop
# --------------------------------------------------------------------------------------


def score_samples(states, texts, group_size: int, rcfg: RewardConfig, weights: dict, agent):
    """Rewards and components for grouped samples; identical (state, action) pairs share a rollout."""
    rewards, comps, actions = [], [], []
    cache: dict[tuple[int, Any], dict] = {}
    for k, text in enumerate(texts):
        si = k // group_size
        st = states[si]
        obs = st.env.get_observation()
        a = response_to_placement(text, obs)
        actions.append(a)
        if a is None:
            c = None
        else:
            key = (si, a)
            if key not in cache:
                cache[key] = rollout_components(st.env, a, rcfg.horizon, agent)
            c = cache[key]
        comps.append(c)
        rewards.append(reward_from_components(c, rcfg, weights))
    return rewards, comps, actions


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def evaluate_greedy_reward(model, tok, states, cfg: GRPOConfig, weights: dict, agent, device: str) -> dict:
    """Greedy policy on held-out states: mean reward, validity and agreement with the 2-ply teacher."""
    import torch

    from blockmind.agents import HeuristicAgent, HeuristicWeights

    teacher = HeuristicAgent(HeuristicWeights(**weights), lookahead=True)
    rcfg = cfg.reward_config()
    rewards, valid, match = [], 0, 0
    tok.padding_side = "left"
    model.eval()
    for i in range(0, len(states), 16):
        chunk = states[i:i + 16]
        obs = [s.env.get_observation() for s in chunk]
        enc = tok(prompt_texts(tok, obs, cfg.prompt_version), return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device)
        with torch.no_grad(), _autocast(device):
            out = model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 repetition_penalty=1.0, max_new_tokens=cfg.max_new_tokens, use_cache=True,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for st, o, t in zip(chunk, obs, texts):
            a = response_to_placement(t, o)
            c = None if a is None else rollout_components(st.env, a, rcfg.horizon, agent)
            rewards.append(reward_from_components(c, rcfg, weights))
            valid += a is not None
            match += a is not None and a == teacher.act(o)
    n = len(states)
    return {"eval_reward": _mean(rewards), "eval_valid_rate": valid / n, "eval_teacher_match": match / n, "eval_n": n}


def run_grpo(cfg: GRPOConfig) -> Path:
    import torch

    run_dir = Path(cfg.output_root) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"
    log_path.write_text("")
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))

    def log(row: dict) -> None:
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in row.items()
                          if k != "samples"}), flush=True)

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    weights = json.loads(Path(cfg.tuning_file).read_text())["selected_weights"]
    rcfg = cfg.reward_config()
    agent = continuation_agent(rcfg.continuation, weights)

    t0 = time.time()
    pool = make_state_pool(list(range(cfg.seed_start, cfg.seed_start + cfg.n_seeds)), weights,
                           cfg.state_max_pieces, cfg.state_every, cfg.state_epsilon)
    eval_pool = make_state_pool(list(range(cfg.eval_seed_start, cfg.eval_seed_start + cfg.n_eval_seeds)), weights,
                                cfg.state_max_pieces, cfg.state_every, cfg.state_epsilon)
    eval_states = random.Random(cfg.seed + 1).sample(eval_pool, min(cfg.n_eval_states, len(eval_pool)))
    order = list(range(len(pool)))
    random.Random(cfg.seed).shuffle(order)
    print(f"state pool {len(pool)} (eval {len(eval_states)}) built in {time.time() - t0:.0f}s", flush=True)

    model, tok, device = build_policy(cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    def do_eval(step: int) -> None:
        te = time.time()
        r = evaluate_greedy_reward(model, tok, eval_states, cfg, weights, agent, device)
        log({"step": step, **r, "eval_seconds": time.time() - te})

    do_eval(0)
    cursor = 0
    for step in range(1, cfg.steps + 1):
        ts = time.time()
        idx = [order[(cursor + i) % len(order)] for i in range(cfg.states_per_step)]
        cursor += cfg.states_per_step
        states = [pool[i] for i in idx]
        obs = [s.env.get_observation() for s in states]
        prompt_ids, comps, texts = sample_completions(
            model, tok, prompt_texts(tok, obs, cfg.prompt_version), cfg.group_size, cfg.temperature,
            cfg.max_new_tokens, device, generator_seed=cfg.seed * 1_000_003 + step)
        t_gen = time.time() - ts

        tr = time.time()
        rewards, rcomps, actions = score_samples(states, texts, cfg.group_size, rcfg, weights, agent)
        adv = group_advantages(rewards, cfg.group_size, cfg.scale_rewards)
        t_rew = time.time() - tr

        # train only on groups with signal and on samples with at least one completion token
        G = cfg.group_size
        live = [k for k in range(len(texts)) if any(adv[g] != 0.0 for g in range((k // G) * G, (k // G + 1) * G))
                and len(comps[k]) > 0]
        tt = time.time()
        model.train()
        stats = {"loss": 0.0, "kl": 0.0, "pg": 0.0, "neg_logp": 0.0, "n_tokens": 0}
        grad_norm = 0.0
        if live:
            opt.zero_grad(set_to_none=True)
            for m in range(0, len(live), cfg.micro_batch):
                mb = live[m:m + cfg.micro_batch]
                p_ids = [prompt_ids[k // G] for k in mb]
                c_ids = [comps[k] for k in mb]
                with torch.no_grad(), model.disable_adapter():
                    ref = completion_logprobs(model, p_ids, c_ids, device)
                cur = completion_logprobs(model, p_ids, c_ids, device)
                seq_losses = []
                for k, lp, rl in zip(mb, cur, ref):
                    a_tok = torch.full_like(lp, adv[k])
                    tl, kl = grpo_token_loss(lp, rl.detach(), a_tok, cfg.beta)
                    seq_losses.append(tl.mean())
                    stats["kl"] += float(kl.detach().mean())
                    stats["pg"] += float(-(a_tok.mean()))
                    stats["neg_logp"] += float(-lp.detach().sum())
                    stats["n_tokens"] += lp.numel()
                loss = torch.stack(seq_losses).sum() / len(live)  # mean over live sequences of the step
                scaler.scale(loss).backward()
                stats["loss"] += float(loss.detach())
            scaler.unscale_(opt)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
            scaler.step(opt)
            scaler.update()
        t_train = time.time() - tt

        n_groups = cfg.states_per_step
        valid = [c is not None for c in rcomps]
        vcomps = [c for c in rcomps if c is not None]
        uniq = [len({actions[k] for k in range(g * G, (g + 1) * G)}) for g in range(n_groups)]
        log({
            "step": step,
            "reward_mean": _mean(rewards),
            "reward_std": math.sqrt(_mean((r - _mean(rewards)) ** 2 for r in rewards)),
            "valid_rate": _mean(valid),
            "groups_with_signal": sum(any(adv[g * G + j] != 0 for j in range(G)) for g in range(n_groups)) / n_groups,
            "unique_actions_per_group": _mean(uniq),
            "rollout_lines": _mean(c["lines"] for c in vcomps),
            "rollout_holes": _mean(c["holes"] for c in vcomps),
            "rollout_agg_height": _mean(c["aggregate_height"] for c in vcomps),
            "rollout_bumpiness": _mean(c["bumpiness"] for c in vcomps),
            "rollout_topped_out": _mean(c["topped_out"] for c in vcomps),
            "loss": stats["loss"],
            "kl": stats["kl"] / max(1, len(live)),
            "pg_term": stats["pg"] / max(1, len(live)),
            "entropy_proxy": stats["neg_logp"] / max(1, stats["n_tokens"]),
            "grad_norm": grad_norm,
            "n_trained_seqs": len(live),
            "lr": cfg.lr,
            "t_gen": t_gen, "t_reward": t_rew, "t_train": t_train,
            "samples": [{"state": f"{states[k // G].seed}:{states[k // G].step}", "reply": texts[k],
                         "reward": rewards[k], "adv": adv[k]} for k in range(min(cfg.log_samples, len(texts)))],
        })
        if cfg.save_every > 0 and step % cfg.save_every == 0 and step < cfg.steps:
            model.save_pretrained(run_dir / "checkpoints" / f"step-{step}")
        if cfg.eval_every > 0 and step % cfg.eval_every == 0 and step < cfg.steps:
            do_eval(step)

    do_eval(cfg.steps)
    model.save_pretrained(run_dir / "adapter")
    tok.save_pretrained(run_dir / "tokenizer")
    if device == "cuda":
        peak = {"max_memory_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
        (run_dir / "gpu_peak_memory.json").write_text(json.dumps(peak) + "\n")
        print("gpu peak memory:", peak, flush=True)
    return run_dir


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="GRPO on Tetris placements from the SFT policy")
    p.add_argument("--config", default=None)
    p.add_argument("--override", nargs="*", default=[])
    ns = p.parse_args(argv)
    run_dir = run_grpo(load_config(ns.config, ns.override))
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()

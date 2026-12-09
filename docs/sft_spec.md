# M3 specification: demonstrations, SFT and LLM evaluation

Versions: `prompt-v1`, `data-v1` (2026-12-07). Changes go in `docs/decisions.md`.

## 1. Prompt and response (`blockmind.prompting`, prompt-v1)

- `build_messages(obs, action_id=None)` returns the chat messages: the
  system prompt, the user prompt, and an optional assistant reply.
- `format_prompt(obs)` writes the board one cell per token (`. . # # ...`),
  with a column index line above it. This is followed by the current and
  next piece and the legal actions, numbered from 1 in `obs.legal_actions`
  order. That order is fixed, sorted by `(rotation, column)`, so for a given
  piece an action ID always means the same placement.
- The assistant reply is exactly `{"action": <id>}`, where `<id>` starts
  at 1.
- `parse_response(text, n_actions)` parses strictly: optional whitespace
  around one JSON object with a single integer key `"action"`. Anything
  else, or an out-of-range ID, returns `None`, which counts as an
  **invalid action**.
- Prompts are built with the tokenizer's chat template (Qwen2.5), using
  `apply_chat_template(..., add_generation_prompt=True)` for inference.

## 2. Demonstration data (`blockmind.data`, data-v1)

The record schema is in `src/blockmind/data/schema.py` as `DemoRecord`:
JSONL with one decision per line. `record_to_observation(rec)` rebuilds the
`Observation` the teacher saw, so prompts are always regenerated from raw
fields and never stored.

Generation (`blockmind.data.generate`) works like this:

- **Teacher:** chosen from the M2 dev results (D-011), with its config
  stored in every record.
- **Games:** each seed plays up to `G` pieces. At every decision the
  teacher's choice is recorded as the label.
- **Exploration:** the move actually played is a uniform random legal
  action with probability `epsilon`, and the teacher's choice otherwise
  (`explored=True` marks the random ones). This puts messier boards into
  the data, the kind the model will reach after its own mistakes, while
  the label is always the teacher's choice.
- **Splits by seed:** `train` uses `DATA_TRAIN_SEEDS` and `val` uses
  `DATA_VAL_SEEDS`. `TEST_SEEDS` is never used.
- **Deduplication:** exact duplicates of `(board, current_piece,
  next_piece)` are removed within each split. Cross-split exact overlap is
  reported. Val records that also appear in train are flagged
  `seen_in_train` in a sidecar report, not deleted.

## 3. SFT training (`blockmind.training.sft`)

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`. The base model's revision is
  recorded in the run config.
- **LoRA defaults:** r=16, alpha=32, dropout=0.05, on all linear
  projections (`q,k,v,o,gate,up,down_proj`).
- **Loss:** computed only on the assistant reply tokens, including the
  end-of-turn token. Every other label is masked to -100.
- **Precision:** fp16 on a T4, since T4 has no bf16. On CPU or Apple's MPS
  it uses fp32, for local smoke tests.
- **Training config:** `configs/sft.yaml` holds the lr (2e-4, cosine,
  3% warmup), effective batch size 16, `max_length` 1024 (longest prompt is
  about 630 tokens), epochs, the number of train examples (a subsample),
  seed, `gradient_checkpointing`, and eval and save steps.
- **Outputs:** the adapter, tokenizer, resolved config, package versions
  and train/eval loss logs go to `runs/<run_name>/`.
- **Tiny overfit test:** 64 train records, about 100 steps. Pass when train
  loss is below 0.05 and greedy exact match on those 64 is 100%. Run it
  locally (CPU or MPS) before any GPU run.

## 4. LLM policy and batched evaluation

- **`HFPolicy(model_name_or_path, adapter_path=None, device=None,
  dtype=None, max_new_tokens=12)`:**
  - `act_batch(observations) -> list[tuple[Placement | None, str]]`
    decodes greedily with left padding and returns the parsed placement
    (or `None`) with the raw text.
  - `name` describes the model and the adapter.
- **`evaluate_batched(policy, seeds, max_pieces, batch_size)`:** in
  `blockmind.evaluation`. It runs games in lockstep, one batched generation
  per step across the active games.
  - It returns the same `EvalReport` and `GameRecord` as `evaluate()`, with
    the same invalid-action rules: an invalid or unparseable reply ends
    that game.
  - With a deterministic policy, results must match `evaluate()` move for
    move.
  - It also records `parse_failures` and a sample of raw replies in
    `summary["llm"]`.
- **Offline evaluation (`blockmind.training.offline_eval`)** on a JSONL
  split reports:
  - exact match with the teacher;
  - the parse-success rate;
  - the invalid rate;
  - mean **regret**, the teacher's best score minus the score of the model's
    choice, computed only over valid replies;
  - accuracy broken down by piece.

  Teacher match and game performance are always reported together; match
  alone is never evidence of stronger play.

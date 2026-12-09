# Decision log

Every change to game rules, reward definitions, data splits or evaluation
seeds is recorded here (plan §11.10). Newest entries go at the bottom.

## D-001: Rules version `rules-v1` (2026-12-07, M0)

The rules in `docs/rules.md` were accepted as proposed. In summary: a 10×20
board with 4 hidden rows, a seeded 7-bag generator, 1 next piece, no hold,
and 100/300/500/800 points for line clears.

## D-002: Drop-only placement model (2026-12-07, M0)

An action is `(rotation, column)` followed by a straight hard drop. There are
no tucks, spins, wall kicks, hold or gravity timing.

- **Why:** it matches the rotation/column action format in the plan. It
  makes the set of legal actions exact and small (at most 34), and it avoids
  needing a rotation system (SRS) to decide which placements are reachable.
- **Cost:** some placements a human could reach, such as sliding under an
  overhang or a T-spin, are impossible here. Results apply to this ruleset
  only.

## D-003: Top-out after line clears (2026-12-07, M0)

The game is over when a hidden-row cell is occupied **after** full rows have
cleared. This rule keeps the hidden rows empty while a piece is being
placed, so every in-bounds placement is reachable. A top-out takes priority
over truncation at `max_pieces`.

## D-004: Numeric action IDs and duplicate merging (2026-12-07, M0)

- **Numeric IDs:** the plan's examples use letter IDs, but T, J and L have up
  to 34 placements, which is more than 26 letters. Action IDs are integers
  starting at 1.
- **Duplicate merging:** placements that lock into the same cells are merged.
  Only the lowest `(rotation, column)` is kept, so the model never has to
  choose between options that are really the same move.
- **Still open:** the order of the action list and the final prompt format
  are deferred to M3. They could bias the model by position.

## D-005: Package layout (2026-12-07, M0)

The code lives in `src/blockmind/tetris/` instead of the plan's
`src/tetris/`, so that `tetris` is not a top-level import name that could
clash with other packages. The simulator is pure Python with no
dependencies. The board is stored as one 10-bit integer mask per row.

## D-006: Python 3.11 via uv (2026-12-07, M0)

The project pins Python 3.11 in `.python-version` to match the Kaggle
runtime. Dependencies are locked in `uv.lock`.

## D-007: Seed sets and evaluation protocol `eval-v1` (2026-12-07, M2)

The fixed, disjoint seed sets are in `src/blockmind/seeds.py`, and the
protocol is in `docs/evaluation_protocol.md`:

| Set | Range | Use |
|---|---|---|
| `TUNE_SEEDS` | 100,000–100,199 | Heuristic tuning |
| `DEV_SEEDS` | 200,000–200,999 | Reports and model selection |
| `DATA_TRAIN_SEEDS` | 1,000,000–1,999,999 | Demonstrations |
| `DATA_VAL_SEEDS` | 3,000,000–3,099,999 | SFT validation |
| `TEST_SEEDS` | 9,000,000–9,000,999 | Final evaluation only; not touched before M5 |

Agents see only the `Observation`: the board, the current piece, 1 next
piece and the legal actions. This matches what the language model sees.

## D-008: Heuristic weight tuning (2026-12-07, M2)

- **Starting point:** the published weights (Yiyuan Lee, 2013). Only the
  ratios between weights matter for choosing a move, so every candidate is
  scaled to length 1.
- **Search:** the default plus 40 random variations. Each weight was
  multiplied by `exp(N(0, 0.35))`, using a fixed random seed of 0.
- **Scoring:** mean lines cleared on the first 50 `TUNE_SEEDS`, with a
  2,000-piece cap. The top 3 and the default were then re-run on all 200
  `TUNE_SEEDS`.
- **Selected:** candidate #2, with lines=0.628577, holes=0.410117,
  aggregate_height=0.640497 and bumpiness=0.162659.
- **Result on the 200 `TUNE_SEEDS`:**

  | Weights | Lines cleared | Games ending early |
  |---|---|---|
  | Default | 761.9 ± 16.0 | 10.5% |
  | Tuned | 783.6 ± 10.3 | 4.5% |

- **Cost:** 724 s of CPU wall time.
- **Caveat:** candidate #4 tied for the top search score but was worse than
  the default on all 200 seeds. Selecting from a small search set inflates
  results, so the reported comparison uses `DEV_SEEDS`.
- **Not tuned separately:** the 2-ply agent uses the same tuned weights.
- **Raw output:** `results/m2/tuning_summary.json`, `results/m2/tuning.log`.

## D-009: Evaluation horizons (2026-12-07, M2)

- **Comparison horizon: 500 pieces** for every agent, including the
  language models later.
  - Why: at most 200 lines are possible in 500 pieces. That is a short
    enough horizon for GPU inference on 1,000 seeds, and long enough that
    weak agents top out.
  - Cost: the 1-ply heuristic almost always survives 500 pieces, so the
    teachers are close to the ceiling at this horizon.
- **Teacher-strength horizon: 5,000 pieces,** reported for the heuristics
  only.
  - Why: the default 1-ply agent's median survival was about 2,700 pieces
    on 16 tuning seeds, so a longer horizon is needed to tell the teachers
    apart.

## D-010: Prompt `prompt-v1` writes one board cell per token (2026-12-07, M3)

Qwen2.5's tokenizer merges runs of cells into single tokens. For example,
`..##......` becomes `..`, `##`, `......`, so a cell's column is not visible
in the tokens.

- **Encoding:** cells are written with spaces between them (`. . # # . . .
  . . .`). This gives exactly 10 tokens per row and uses the `.`/`#` symbols
  from the plan. A `0 1 … 9` column index line comes before the board.
- **Cost:** the board takes about 200 tokens instead of about 70. With the
  chat template, a full example is 290–640 tokens.
- **Measured row lengths in tokens:**

  | Encoding | Tokens per row |
  |---|---|
  | `..##......` | 2–6 |
  | `0011000000` | 11, one token per cell |
  | `. . # #` (chosen) | 10, one token per cell |

- **Unchanged:** `render_observation` (rules §12) remains the human-readable
  debug view. The model prompt is `blockmind.prompting.format_prompt`.
- **Action order:** fixed, sorted by `(rotation, column)` (D-004). Because
  each piece's legal list is the same on every board, an action ID always
  means the same placement for that piece. A shuffled-order ablation is
  left for later.

## D-012: Demonstration exploration rate ε = 0.05 (2026-12-07, M3)

The executed move is random with probability ε. The label is always the
teacher's choice. Measured on 40 train seeds with the 1-ply teacher and up
to 150 pieces per game:

| ε | Games ending early | Board height (10th / 50th / 90th / 99th percentile) |
|---|---|---|
| 0 | 0 of 40 | 2 / 4 / 8 / 12 |
| 0.02 | 1 of 40 | 3 / 5 / 9 / 14 |
| 0.05 | 7 of 40 | 3 / 7 / 15 / 19 |
| 0.1 | 24 of 40 | 4 / 9 / 16 / 20 |

ε = 0.05 covers both clean and messy boards, like the ones the model will
reach after its own mistakes, without most games ending early. With
ε = 0, the model would never see a board higher than 12 rows during
training.

## D-011: Teacher is the 2-ply heuristic with tuned weights (2026-12-07, M3)

On `DEV_SEEDS`, 1,000 games each, with a 500-piece horizon:

| Agent | Lines cleared | Games ending early |
|---|---|---|
| Random | 0.0 | 100% |
| 1-ply, default weights | 194.7 ± 0.6 | 1.4% |
| 1-ply, tuned weights | 196.1 ± 0.3 | 0.4% |
| 2-ply, tuned weights | 198.3 ± 0.0 | 0% |

- **Choice:** the 2-ply agent is the strongest and becomes the teacher. It
  uses only the visible next piece, which is information the model also
  has.
- **Cost:** about 12× slower than 1-ply. That only matters for data
  generation (minutes on CPU).
- **Pending:** long-horizon (5,000-piece) results are added to the M2
  report when the run finishes.
- **Base model probe:** the untrained base model, Qwen2.5-0.5B-Instruct,
  on 8 dev positions answered `{"action": 1}` (always the first action)
  5 times and a bare `1` 3 times. The bare `1` is invalid under strict
  parsing.

## D-013: Local overfit test result and change of plan (2026-12-07, M3)

- **Original setup:** 64 records at an effective batch of 16 (4×4). On a
  16 GB M2 Mac this ran out of memory: swap reached 13.5 of 14 GB, and
  step 1 took about 6 minutes. I stopped it.
- **Smaller rerun:** 32 records, batch 1 × accumulation 4, gradient
  checkpointing on, lr 5e-4 with cosine decay, 80 steps (10 epochs). It
  took 22 minutes on the Mac's GPU (MPS) at fp32.
- **Loss:** 0.72 at step 1, flat at 0.34–0.36 from step 20 to step 45, and
  0.26–0.30 at the end. The pass mark was < 0.05.
- **Answers on the 32 training records (greedy decoding):**

  | Metric | Result |
  |---|---|
  | Valid replies (parse rate) | 100% |
  | Invalid replies | 0% |
  | Exact match with the teacher | 28% (9 of 32) |

  For comparison, the untrained base model answered `{"action": 1}` 5 times
  and a bare `1` 3 times on 8 positions. Always giving each piece's most
  common answer would score 11 of 32 on these records.

- **Interpretation:** the pipeline works. The masking, adapter save and
  load, and answer parsing are all correct, and I decoded a training
  example to confirm the board is in the input. But in 10 epochs the model
  learned the answer format and each piece's usual answer, not
  board-specific choices. **The overfit criterion was not met.**
- **Decision:** rerun the overfit test on a Kaggle T4 with 32 records and
  400 steps (50 epochs) at a constant lr, as `kaggle/run_sft.sh overfit`,
  before the pilot. Reading the board from text may be the main difficulty
  for a 0.5B model (plan §12). If it still can't memorise 32 boards,
  revisit the prompt before spending GPU hours on the main SFT run. One
  option is adding column heights to the prompt.

## D-014: One GPU on Kaggle's "T4 x2" (2026-12-07, M3)

- **Situation:** Kaggle's T4 machine has 2 GPUs, and its P100 option now
  maps to the same "GPU T4 x2" machine. With 2 GPUs visible, the HF
  Trainer silently wraps the model in DataParallel, which doubles the
  effective batch size.
- **Decision:** `kaggle/run_sft.sh` sets `CUDA_VISIBLE_DEVICES=0`. Training
  and evaluation run on 1 GPU until 2-GPU training is shown to help (plan
  §8).

## D-015: Kaggle run #1 failed under DataParallel; batch modes per session (2026-12-08, M3)

- **What happened:** the first overfit job waited about 7 hours in
  Kaggle's free T4 queue. When it ran, it crashed after about 2 minutes
  (0.03 GPU h) with `Caught ValueError in replica 1 on device 1 ...
  Pointer argument cannot be accessed from Triton (cpu tensor?)`.
- **Cause:** the job was pinned to the dataset version from before D-014,
  so both GPUs were visible and the Trainer used DataParallel.
- **Environment the job reported:** Python 3.13.16, torch 2.11.0+cu130,
  transformers 5.26.0, peft 0.22.0, accelerate 1.16.0. The pinned packages
  installed cleanly.
- **Fix:** `CUDA_VISIBLE_DEVICES=0` is now set in both `kernel_main.py` and
  `run_sft.sh`, and the script asserts that exactly one GPU is visible.
- **Batching:** because queue waits are long, one submission now runs
  several modes in sequence (`overfit` then `pilot`). A failed mode does not
  stop the next one.

## D-016: Kaggle run #2 ran out of GPU memory; compute logits only at reply positions (2026-12-08, M3)

- **What happened:** with one GPU (D-015) both modes started training,
  then ran out of memory in the backward pass (`torch.OutOfMemoryError ...
  Tried to allocate 1.56 GiB`, 14.5 of 14.56 GiB in use).
  - Overfit (batch 4, no gradient checkpointing): failed around epoch 7.
    Loss was 0.36 and still on a plateau.
  - Pilot (batch 4×4): failed about 10 steps in.
  - The session used about 0.37 GPU h.
- **Cause:** the default causal-LM loss projects every position onto the
  152k-token vocabulary and upcasts to fp32. That is 4 × ~650 × 151,936 ×
  4 bytes ≈ 1.6 GB, plus its softmax and gradient. Only about 9 positions
  per example carry a label.
- **Fix:** `ReplyOnlyLossTrainer` in `training/sft.py` passes a boolean
  `logits_to_keep` mask (B, T). The model then projects only the positions
  that predict a reply token.
  - A test checks that the loss and the `lm_head` gradients equal the
    default loss, with and without `num_items_in_batch` (gradient
    accumulation normalisation).
  - Eval now reports `eval_loss` only (`prediction_loss_only=True`).
  - `run_sft.sh` also sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Still open:** the loss plateau. It also showed on the Mac (D-013) at
  about 0.3 per reply token, which means roughly 3 nats on the action-ID
  digits, near chance. The 400-step overfit on the T4 is the test of
  whether the model can memorise 32 examples at all.

## D-017: Kaggle run #3, the pilot learns no more than the action-ID prior; main SFT run on hold (2026-12-08, M3)

- **Run:** notebook v3, overfit then pilot, with D-016. Both modes
  finished and memory was fine. GPU time about 0.35 h
  (overfit 275 s, pilot 978 s, plus setup).
- **Overfit:** 32 records, 400 steps, batch 4, constant lr 5e-4, 50 epochs.
  - Loss stayed between 0.30 and 0.40 for about 250 steps, then fell to
    0.04 by step 400.
  - Greedy exact match was 26/32 (81%), with 100% parse success.
  - Train loss passes (< 0.05). Exact match does not reach the 100% target.
  - So the model can fit specific boards, but only slowly.
- **Pilot:** 4,800 records, 300 steps of batch 16, lr 2e-4 cosine.
  - Throughput was 5.77 examples/s, so one pass over 88k records takes
    about 4.2 h.
  - Eval loss went 0.407 → 0.399 → 0.398.
  - On val500: exact match 9.2%, regret 5.81, 0% invalid.
  - On DEV (20 games, 500 pieces): 0 lines in every game and a game-over
    rate of 1.0.
- **Baselines on the same val500:**
  - Random legal move: exact 5.2%, regret 6.88.
  - Always the most common teacher ID for the current piece, ignoring the
    board: exact 13.0%, regret 5.58.
  - The pilot is below that board-blind prior, so it has not learned to
    read the board yet.
- **Decision:** the main run (about 4 GPU h for one epoch) is not
  launched until a cheaper test shows the loss leaving the plateau. The
  next step needs the user's choice: a longer pilot with the same prompt,
  or prompt changes (column heights, per-action outcomes).

## D-018: prompt-v2 with per-action outcomes; A/B pilot against a longer prompt-v1 pilot (2026-12-08, M3)

- **Why:** the prompt-v1 pilot did not beat the board-blind piece prior
  (D-017). The user chose to test an easier input format and a longer
  prompt-v1 run in the same GPU session.
- **prompt-v2** (`blockmind.prompting`, selected with `prompt_version` in the
  SFT config and `--prompt-version` in offline_eval and eval_llm):
  - Keeps the prompt-v1 board block.
  - Adds `COLUMN_HEIGHTS` and `HOLES` for the current board.
  - Gives each legal action the outcome of placing the current piece there,
    for example `7: rot=0 col=6 lines=1 holes=5 height=55 bump=5`, plus
    `TOP_OUT` if the placement ends the game.
  - These are the raw quantities the heuristic scores. They come with no
    weights, no ranking and no next-piece lookahead, so the model still has
    to learn the trade-off and how to use NEXT_PIECE (the teacher is 2-ply).
  - The reply format is unchanged.
- **Checked:**
  - The outcomes reproduce the 1-ply heuristic score exactly (0 mismatches
    on 2,000 val states, plus unit tests).
  - On 2,000 val states the 1-ply argmax agrees with the 2-ply teacher 68.4%
    of the time. That is a reference for how far reading the listed
    outcomes alone could go.
- **Cost:**
  - prompt-v2 averages 942 tokens (max 1,285); prompt-v1 averages 569
    (max 688).
  - Compact field names saved about 190 tokens per prompt over the first
    draft.
  - `max_length` is 1408 for v2.
- **Research caveat:** with v2 the model ranks given outcomes rather than
  working them out from the grid. GRPO results on v2 must be reported with
  that caveat, and v1 stays the stricter setting.
- **A/B setup** (`run_sft.sh` modes `pilot_v2`, `pilot_v1long`):
  - Same 9,600 records, 600 steps × 16, lr 5e-4 cosine.
  - Eval loss every 150 steps.
  - val500 offline eval and 50 DEV games each.
  - Compared against the D-017 baselines: piece prior 13.0% exact and
    regret 5.58; random 5.2% and 6.88.

## D-019: A/B result, prompt-v2 learns and prompt-v1 does not; main SFT run on prompt-v2 (2026-12-08, M3)

- **Run:** Kaggle notebook v4. Both modes finished. GPU time about 1.6 h
  (pilot_v2 3,569 s, pilot_v1long 1,850 s, plus setup).

| | val500 exact | regret | best-score rate | eval loss (steps 150/300/450/600) | 50 DEV games, 500 pieces | train speed | peak GPU memory |
|---|---|---|---|---|---|---|---|
| prompt-v2 | **0.496** | **2.11** | 0.53 | 0.316 / 0.305 / 0.294 / 0.257 | 2.5 lines, 27.2 pieces, all topped out | 3.13 ex/s | 12.5 GB |
| prompt-v1 (twice D-017's steps) | 0.114 | 6.29 | 0.126 | 0.404 / 0.399 / 0.397 / 0.394 | 0 lines, 14.1 pieces | 5.86 ex/s | 10.4 GB |
| piece prior (D-017) | 0.130 | 5.58 | | | | | |

- **Reading the results:**
  - prompt-v1 does not leave the prior even with 600 steps at lr 5e-4.
  - prompt-v2 learns. Its eval loss was still falling at the end of the
    pilot.
  - prompt-v2's play is still weak. At 50% teacher match, mistakes compound
    and games end after about 27 pieces.
  - For reference, the 1-ply argmax agrees with the teacher 68% of the time
    (D-018), so there is clear headroom in teacher match.
- **Decision:** the main SFT run uses prompt-v2 (`run_sft.sh` mode
  `main_v2`).
  - 3,300 steps × 16 = 52,800 records, a single pass with no repeats.
  - lr 5e-4 cosine (validated in the pilot), `max_length` 1408.
  - Eval loss every 500 steps; a checkpoint every 500 steps.
  - Then val500 offline eval and 100 DEV games.
  - Expected about 4.7 h of training and about 5.5 GPU h in total, inside
    the 6 h SFT budget.
  - The user authorised the main run once the pilot was healthy.
- **Caveat** (D-018): the model ranks outcomes it is given; it does not
  derive them from the grid.

## D-020: main SFT run (prompt-v2), result (2026-12-09, M3)

- **Run:** Kaggle notebook v5, mode `main_v2` (D-019). It queued about
  14 h, then ran from about 05:08 to 10:38 IST.
  - GPU time 23,358 s (6.49 h): 15,351 s of training, then evaluation.
  - The 100 DEV games took 7,900 s, because the model now plays all 500
    pieces of every game.
  - That is about 0.5 h over the 6 h SFT budget.
  - Training ran at 3.53 examples/s; peak memory 12.55 GB.
- **Eval loss** at steps 500 to 3,300: 0.199, 0.168, 0.152, 0.146, 0.128,
  0.125, 0.126. Train loss averaged 0.180.
- **val500 offline:**
  - Exact match 0.704 (pilot 0.496; piece prior 0.130).
  - Mean regret 0.85; best-score rate 0.748.
  - 0% invalid, 100% parsed.
- **DEV games** (first 100 DEV seeds, 500 pieces):
  - 197.37 ± 0.40 lines and a score of 22,708 ± 110.
  - Every game reached 500 pieces; game-over rate 0.
  - 0 parse failures in 50,000 decisions.
- **Same protocol, for comparison:**
  - 2-ply teacher: 198.3 lines, score 22,052.
  - 1-ply tuned: 196.1 lines, score 21,829, game-over 0.004.
  - The SFT model clears slightly fewer lines than the teacher but scores
    higher, which suggests more multi-line clears.
  - The baselines used 1,000 DEV games and the SFT model 100, so the
    confidence intervals are not directly comparable.
- **Caveat:** this is prompt-v2, where each action's outcome is given
  (D-018).
- **Next:** a 5,000-piece horizon check, then M4 (GRPO) from this adapter.

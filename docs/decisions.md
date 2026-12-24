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

## D-021: GRPO design, reward chosen by CPU experiments; custom loop; unscaled advantages (2026-12-09, M4)

- **Headroom check** (150 states from seeds 1,900,000–1,900,005; every legal
  action scored by a 20-piece rollout with identical future pieces):
  - The 2-ply teacher's choice is the reward argmax in only 16% of states,
    with a mean gap of 2.4 single clears.
  - So a rollout reward does rank actions differently from the teacher.
- **Is higher reward better play?** Tested with an agent that takes the
  argmax of the reward averaged over 3–4 random futures. The futures reshuffle
  the rest of the current bag behind the visible next piece and reseed the
  RNG, so they do not peek at the real future. Continuation: 1-ply tuned.
  Games: 8 DEV games.
  - **Score over 20 pieces, no terminal term:** the agent tops out in every
    game, at about 92 of 300 pieces with 27 holes on average. Teacher: 0
    top-outs, 0.3 holes. The reward is exploitable: it ignores the board
    left behind.
  - **Adding the tuned heuristic value of the final board, horizon 20:**
    still tops out in every game (about 60–80 pieces).
  - **Cause:** the continuation repairs most moves within 20 pieces, so
    candidates nearly tie and sampling noise picks among them. The agent
    keeps making slightly bad moves on the strength of repairs it never
    makes.
  - **Horizon sweep** (lines + terminal value, 200 pieces, 8 games):

    | Horizon | Score | Lines | Top-outs | Mean holes |
    |---|---|---|---|---|
    | 0 (= 1-ply) | 8,700 | 76.4 | 0 | 1.61 |
    | 1 | 8,662 | 78.6 | 0 | 0.31 |
    | 3 | 9,012 | 77.8 | 0 | 1.13 |
    | 6 | 8,700 | 72.4 | 0 | 9.64 |
    | Teacher | 8,650 | 78.5 | 0 | 0.31 |

- **Reward chosen:**
  - w_lines × (lines over the candidate move plus a 3-piece 1-ply rollout),
    minus the tuned heuristic penalty on the final board (holes, aggregate
    height, bumpiness), minus 20 for a top-out.
  - Invalid replies get −20.
  - The weights are the tuned heuristic weights (D-008); no new constants.
  - Expected effect: move the SFT policy (70% teacher match) toward
    teacher-level or slightly better decisions. A large gain over the
    teacher is not expected.
- **Implementation:** a custom PyTorch + PEFT loop (`blockmind.rl.grpo`),
  not TRL, for the reasons in `docs/grpo_spec.md` §1.
  - The SFT adapter is merged into the base weights and a fresh LoRA is
    trained on top. `disable_adapter()` is the reference policy.
  - Evaluation stacks the adapters (`--base-adapter` plus `--adapter`).
- **Unscaled advantages:** in the Mac smoke run, a reward gap of 0.16
  inside a group became an advantage of +2.6 under std normalisation.
  Rewards are in meaningful heuristic units, so the default is
  `scale_rewards: false` (advantage = r − group mean).
- **Mac smoke test** (real SFT adapter, 2 steps, 2 states × 8 samples):
  - Valid rate 1.0; every group had signal; 2.5–3.5 distinct actions per
    group.
  - KL 0 at step 1 and 2e-5 at step 2.
  - Grad norm 0.56–0.77.
  - The eval rows ran at the start and the end.

## D-022: GRPO Kaggle run #1 ran out of memory; gradient checkpointing and a smaller state pool (2026-12-09, M4)

- **What happened** (notebook v6: grpo_pilot, then grpo_main, then
  grpo_eval):
  - The SFT adapter was found.
  - The state pool (200 seeds, 8,305 states) took 835 s to build on CPU.
  - The step-0 eval ran: reward −26.25, valid 1.00, teacher match 0.70 on
    64 held-out states.
  - Step 1 then ran out of memory in the training forward pass, at 14.36 of
    14.56 GiB.
  - The health gate correctly skipped grpo_main, so grpo_eval had nothing to
    evaluate.
  - GPU time was about 0.27 h.
- **Cause:** a micro-batch of 4 sequences of about 1,000–1,300 tokens with
  fp32 weights and full activations, plus allocator buffers left over from
  sampling 32 sequences. The SFT run with the same inputs already peaked at
  12.5 GB.
- **Fix:**
  - `gradient_checkpointing: true`.
  - `use_cache=True` is passed explicitly to `generate`, because
    checkpointing sets `config.use_cache=False`, which would make sampling
    recompute the whole prompt for every token.
  - `torch.cuda.empty_cache()` after sampling.
  - `n_seeds: 30` (about 1,250 states, enough for 240 steps × 4 states).
  - A test runs the tiny end-to-end GRPO loop with checkpointing on.

## D-023: GRPO run #2 completed; it did not beat SFT, so SFT main v2 goes to M5 (2026-12-09, M4)

- **Run** (notebook v7, D-022 fixes): grpo_pilot (30 steps), then grpo_main
  (240 steps; the health gate passed), then grpo_eval. Peak GPU memory was
  5.0 GiB. GPU time was 1.97 h (pilot 0.22, main 1.01, eval 0.74).
- **Results** (details in `results/m4/grpo_summary.md`):
  - **val500:** exact match 70.6% vs SFT 70.4%; regret 0.838 vs 0.85. This
    is within noise.
  - **DEV, same 50 seeds:** 193.7 lines vs 197.5; score 21,804 vs 22,738;
    2 game-overs vs 0. GRPO scored lower on 39 of 50 seeds.
  - **Eval reward on 64 held-out states:** flat (−26.25 → −26.37).
- **Reading:**
  - Training reward rose from −38.5 to −30.8, but the held-out reward did
    not move.
  - Groups with reward variance fell from 78% to 27%, and distinct actions
    per group from 2.6 to 1.4.
  - So the policy mostly sharpened on its own preferred moves (entropy
    halved). It did not find better ones.
  - Slightly higher stacks and more holes in games fit the 3-piece reward
    being shorter-sighted than the 2-ply teacher the SFT model imitates.
- **Two non-finite gradient steps** (40 and 151) were skipped by the fp16
  GradScaler; the weights were unaffected.
- **Decision:**
  - SFT main v2 is the model for M5.
  - The GRPO adapter is reported as a negative result. It can be included
    in M5 as a secondary comparison if the budget allows.
  - No further GRPO tuning runs. About 8.9 of the 20 GPU hours remain, and
    M5 is the priority.

## D-024: Score-seeking teacher passes the go/no-go check (2026-12-10, M4)

- **Why:**
  - On 500-piece games, lines are capped at 200 (2,000 cells / 10).
    SFT clears 197.5, so lines cannot show further gains.
  - Score can: the model averages about 115 points per line, mostly single
    clears, while a 4-line clear pays 200 per line.
  - The GRPO reward (D-021) also penalised the tall stacks that 4-line
    clears need.
- **Agent:** `blockmind.agents.score_agent.ScoreAgent`.
  - 2-ply on the visible next piece, the same search as the current
    teacher.
  - Keeps column 9 as a well and stacks the other nine columns flat.
  - Pays `tetris` for a 4-line clear and `small_clear × lines` (negative)
    for 1–3 lines.
  - Quadratic height penalty above `safe_height`.
  - Tests: `tests/test_score_agent.py` checks values against an independent
    reference built from `simulate()`, plus behaviour.
- **Tuning** on TUNE_SEEDS (random search, 49 candidates, 500 pieces,
  objective mean score):
  - 100000–100047 for the search; the top 4 were confirmed on 100100–100199.
  - Selected candidate 17: confirm score 32,680, 1% game over. Weights are in
    `results/m4/score_teacher_summary.md`.
- **DEV check** (500 pieces):
  - DEV100 score 32,719 vs SFT 22,708 and the lines teacher 22,088.
  - Higher than SFT on 99 of 100 seeds; 1 game over in 100.
  - DEV50: 32,400 vs SFT 22,738.
- **Move agreement with the lines teacher:** 65–74%. It clears 24.4 times
  4 lines per game, against 0.1 for the lines teacher.
- **Decision:**
  - Go to step 2: build training data from this teacher on DATA_TRAIN seeds
    (CPU), then a short GPU run (DPO or continued SFT) from the SFT adapter.
  - The M4 comparison metric becomes **score** on DEV50, with lines and game
    over reported alongside.
  - GPU budget: about 8.9 h left; M5 needs about 3 h.

## D-025: Score-teacher data and continued SFT run (2026-12-10, M4)

- **Data** (CPU, `blockmind.data.generate --teacher score2ply`):
  - Weights from `results/m4/score_teacher_selection_summary.json`, rounded
    to 3 decimals; exactly the DEV-checked teacher.
  - 200 pieces per game; ε = 0.05 random moves.
  - **Own-play states:** DATA_TRAIN seeds 1,100,000–1,100,239, played by the
    score teacher. 44,067 records. 66 of 240 games topped out, because a
    random move is often fatal on the tall stacks this teacher builds.
  - **SFT-like states:** DATA_TRAIN seeds 1,200,000–1,200,079, played by the
    lines teacher (`--behaviour lines2ply`) and labelled by the score
    teacher. 15,840 records. These cover the boards the current SFT model
    reaches, so the model learns to switch style from there.
  - **Val:** DATA_VAL seeds 3,010,000–3,010,029, own play. 5,639 records.
  - Dropped 70 train and 4 val states with no survivable move (label value
    ≤ −1e5). 104 cross-file duplicates were removed.
  - Final: `data/processed/score_train.jsonl` (59,733) and `score_val.jsonl`
    (5,639). `blockmind.data.validate`: 0 invalid, 0 duplicates; 58 val states
    also appear in train (1%).
  - prompt-v2 length: mean 950 tokens, max 1,324 in a 2,000-record sample;
    nothing exceeds max_length 1408.
- **Training:**
  - Why continued SFT rather than DPO: the score teacher changes about a
    third of moves, which is a new style rather than a small correction.
    SFT already copied the lines teacher to teacher-level play (D-020).
  - New `SFTConfig.init_adapter` loads the prompt-v2 SFT adapter as a
    trainable LoRA, tested in `tests/test_sft.py`.
  - Kaggle mode `score_sft`: 1,500 steps × 16 = 24,000 records, lr 3e-4
    cosine, eval every 375 steps. About 1.9 h of training.
- **Evaluation in the same session:**
  - The starting adapter on score_val500 (baseline).
  - The new adapter on score_val500 and on the old val500.
  - 50 DEV games (500 pieces), seeds 200000–200049, comparable to the SFT
    (22,738) and GRPO results.
- **Expected GPU time:** about 2.5–2.8 h. Total so far is about 11.1 h.

## D-026: Score-SFT result: +18% score, but 20% game-over (2026-12-10, M4)

- **Run:** notebook v8, mode `score_sft`. It completed; GPU time was 3.0 h
  (training 2.24 h, evals 0.76 h).
- **Offline, score_val500:** exact match 62.8% → 67.2%; regret 4.09 →
  3.12. The model moved toward the score teacher, but it is still well
  short of a perfect copy.
- **DEV50** (same seeds as SFT and GRPO): see
  `results/m4/sft_score_summary.md`.

  | Metric | SFT main v2 | Score SFT | Change |
  |---|---|---|---|
  | Score | 22,738 | 26,836 | +18%; higher on 43 of 50 seeds |
  | Lines | 197.5 | 177.9 | |
  | Pieces | 500 | 463.4 | |
  | Game over | 0 / 50 | 10 / 50 | |

- **Reading:**
  - The model learned the style: score per line rose from 115 to 151, and
    its final stacks are taller (max height 10.6 vs 4.4).
  - It does not execute the style as safely as the teacher, which lost 1
    game in 50. A teacher that keeps stacks around height 8–10 leaves
    little room for the model's imitation errors.
  - The plan's primary metrics now disagree: score is better; lines,
    survival and game-over rate are worse.
- **GPU used:** about 14.1 of 20 h; about 5.9 h remain.
- **Next:** no further training. A safer teacher plus retraining (about
  3 h) and M5 do not both fit the remaining budget with a margin. Which
  model(s) go to M5 is the user's decision.

## D-027: M5 final evaluation protocol (2026-12-11, M5)

- **Choice (user, 2026-12-11):** option A. Both models go to the final
  test: SFT main v2 (the main result) and score SFT (secondary, higher
  score but less safe on DEV).
- **Games:** the first 100 `TEST_SEEDS` (9,000,000–9,000,099), 500
  pieces each. TEST seeds are used here for the first time. Nothing is
  selected or tuned on these results.
- **Protocol (same for both models):** LoRA merged into the base model,
  fp16, greedy decoding, prompt-v2, 64 games in flight. SFT main v2 was
  evaluated on DEV without merging (D-020), so on TEST it uses the same
  merged path as score SFT.
- **Order:** SFT main v2 first. If the Kaggle session is cut short, the
  main result is already written.
- **Baselines (CPU, same 100 seeds):** random, 1-ply and 2-ply tuned
  heuristics (the lines teacher), and the score teacher (D-024).
- **Estimate:** about 2.9 GPU h (about 9.5 decisions/s, about 96,000
  decisions); about 5.9 h remain before the run.
- **Integrity check:** the score adapter downloaded from Kaggle run #8
  reproduces that run's DEV moves exactly on seeds 200000–200001.

## D-028: M5 final test results (2026-12-11, M5)

- **Run:** Kaggle notebook v9, mode `m5_test`; it completed. GPU time was
  2.37 h (SFT main v2 1.25 h, score SFT 1.13 h), under the 2.9 h
  estimate. No reply failed to parse (0 of 50,000 and 0 of 43,458
  decisions).
- **Integrity:** `m5_report` replays every game from its recorded
  actions. Replayed lines, score and pieces match all 600 records.
- **Results**, first 100 `TEST_SEEDS`, 500 pieces
  (`results/m5/m5_summary.md`, `results/m5/m5_results.svg`):

  | Agent | Lines | Score | Game over |
  |---|---|---|---|
  | Lines teacher (2-ply) | 198.3 ± 0.2 | 22,033 ± 81 | 0% |
  | Score teacher (2-ply) | 193.6 ± 3.2 | 32,302 ± 677 | 1% |
  | **BlockMind SFT (main)** | 197.4 ± 0.3 | 22,676 ± 116 | 0% |
  | BlockMind score-SFT | 166.2 ± 10.5 | 25,376 ± 1,621 | 27% |

- **Main result (SFT main v2):**
  - It survives every game.
  - It clears 0.9 ± 0.4 fewer lines than its teacher.
  - It scores 643 ± 145 more points than its teacher, with a higher score
    on 81 of 100 seeds. It makes slightly more multi-line clears
    (115 vs 111 points per line).
  - Its DEV result (197.5 lines, 0 game over) held on TEST.
- **Score SFT:**
  - It scores 2,700 ± 1,643 more than SFT, with a higher score on 78 of
    100 seeds.
  - It loses 27 of 100 games (DEV: 10 of 50) and clears 31 fewer lines.
  - In the 73 games it survives, it averages 29,649 points and 194 lines.
  - It stays 6,926 points below its own teacher.
  - On the plan's primary metrics (§7), it trades lines and survival for
    score. It is reported as a secondary, higher-variance model.
- **Not changed:** no model, prompt or setting was changed after these
  results. TEST seeds 9,000,100 and above are unused.
- **GPU used:** about 16.5 of 20 h.

## D-029: Long-game test on unused TEST seeds (2026-12-24, M5 follow-up)

- **Why:** at 500 pieces the lines metric saturates. 500 pieces allow at
  most 200 lines, and the lines teacher, the 1-ply heuristic and SFT main
  v2 are all within 4 lines of that with 0% game over (D-028). A longer
  horizon tests whether the model keeps a playable board where the
  shorter test cannot separate the agents.
- **Seeds:** `TEST_SEEDS[100:140]`, i.e. 9,000,100–9,000,139. They are
  unused so far. They are fixed before the run, and no other TEST seed is
  used.
- **Horizon:** 1,000 pieces, so at most 400 lines.
- **Model:** SFT main v2 only (sha256 2d3f93b2…), with the same protocol
  as D-027: merged LoRA, fp16, greedy, prompt-v2, 40 games in flight.
  Score SFT is left out: it already lost 27% of 500-piece games, and the
  GPU budget is limited.
- **Baselines:** random, the 1-ply tuned heuristic, the lines teacher and
  the score teacher. They run on CPU on the same seeds and horizon.
- **Why 40 × 1,000 rather than 20 × 2,000:**
  - Run #9 measured about 11 decisions/s with both 64 and 36 games in
    flight, so time is set by the number of decisions.
  - 40,000 decisions comes to about 1.0–1.1 GPU hours, within the
    approved 1.1 h.
  - Fewer than 36 games in flight is untested, and a 20-game batch might
    be slower.
  - 40 games also give a better estimate of the game-over rate.
- **Reported:**
  - lines, score, pieces and game-over rate;
  - paired SFT minus lines teacher;
  - all games replay-verified (`m5_report --dir results/m5_long --n 40
    --decision D-029`).
- **Not done:** nothing is tuned or selected on these results. No model,
  prompt or setting changes after them.
- **Code:**
  - `--seed-offset` was added to `eval_llm` and `run_m5_baselines`.
  - `m5_report` now scales its axes to the horizon and refuses agents
    run on different seeds or horizons.
  - The new Kaggle mode is `m5_long`.

## D-030: Long-game test results (2026-12-24, M5 follow-up)

- **Run:** Kaggle notebook v10, mode `m5_long`; it completed. GPU time was
  0.98 h, within the approved 1.1 h. No reply failed to parse (0 of
  39,563 decisions).
- **Integrity:** `m5_report` replayed all 200 games from their recorded
  actions, and every one matched its record.
- **Results**, `TEST_SEEDS[100:140]`, 1,000 pieces, at most 400 lines
  (`results/m5_long/m5_summary.md`):

  | Agent | Lines | Score | Game over |
  |---|---|---|---|
  | Heuristic 1-ply (tuned) | 396.3 ± 0.7 | 44,128 ± 225 | 0 / 40 |
  | Lines teacher (2-ply) | 397.9 ± 0.4 | 44,442 ± 175 | 0 / 40 |
  | Score teacher (2-ply) | 374.0 ± 23.6 | 62,842 ± 4,216 | 3 / 40 |
  | **BlockMind SFT (main)** | 392.9 ± 9.2 | 45,532 ± 1,099 | 1 / 40 |

- **Main result:**
  - SFT main v2 lost one game: seed 9,000,130, where it topped out after
    563 pieces with 208 lines. On that seed the lines teacher cleared 398
    lines and the 1-ply heuristic 396.
  - In the other 39 games it cleared 397.7 lines on average (minimum 395),
    0.2 below the teacher on the same seeds.
  - It scored more than the teacher on 36 of 40 seeds (+1,090 ± 1,105),
    the same pattern as at 500 pieces.
- **Reading:** across 140 TEST games this is the first game SFT has lost.
  Neither heuristic lost any of the 40 long games. One loss in 40 is too
  few to estimate a rate. It does show that the model's play is not as
  reliably safe as its teacher's over a longer horizon.
- **Not changed:** no model, prompt or setting changed after these
  results. TEST seeds 9,000,140 and above are unused.
- **GPU used:** about 17.5 of 20 h.

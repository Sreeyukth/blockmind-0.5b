---
base_model: Qwen/Qwen2.5-0.5B-Instruct
base_model_revision: 7ae557604adf67be50417f59c2c2f167def9a775
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
tags: [lora, sft, falling-block-puzzle, game-playing, imitation-learning]
---

# BlockMind-0.5B

BlockMind is a LoRA adapter for Qwen2.5-0.5B-Instruct. Given a text
description of a falling-block puzzle board, it picks where to place the
current piece. It was trained by supervised fine-tuning (SFT) to imitate
a hand-written 2-ply search agent.

There are two adapters:

| Adapter | What it learned from | Use it when |
|---|---|---|
| **`sft_main_v2`** (main) | A lines-clearing 2-ply teacher | You want safe, steady play. It survived all 100 test games of 500 pieces, and 39 of 40 of 1,000 pieces. |
| `sft_score` (secondary) | `sft_main_v2`, further trained on a score-seeking teacher | You want a higher average score and accept that about 1 game in 4 is lost. |

On 100 held-out test games, `sft_main_v2` played as well as its teacher
(see [Evaluation](#evaluation)). It did not beat the teacher on lines
cleared, and it plays only through the structured prompt described below.

Read this as a case study, not a strong player. The prompt lists the
outcome of every legal move, and a 1-ply heuristic that weights the same
four numbers on a CPU clears 196.7 lines against the model's 197.4. What
the model learned is close to that weighting. The value of this release
is the measured, reproducible record of what imitation learning got a
0.5B model on a 20 GPU-hour budget, including the parts that did not
work.

## Model details

- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct`, revision `7ae5576`,
  Apache-2.0. That revision has been the only one on the Hub since
  2024-09-25, so every run used it.
- **Adapter:** LoRA, r 16, alpha 32, dropout 0.05, on every attention and
  MLP projection (`q,k,v,o,gate,up,down`). It has 8.8 M trainable
  parameters, stored as fp32 (35 MB).
- **Output:** one line of JSON, `{"action": N}`, where N indexes the list
  of legal placements in the prompt.
- **Decoding:** greedy, at most 12 new tokens.
- **Game rules (rules-v1, [docs/rules.md](rules.md)):**
  - 10 × 20 board; the piece is dropped straight down with no sliding or
    spinning in place.
  - 7-bag randomiser; one next piece is shown.
  - Line clears score 100 / 300 / 500 / 800 for 1–4 lines.
  - A game ends at top-out or after 500 pieces.

## Intended use

- **Intended:**
  - Research and teaching on fine-tuning small language models for
    sequential decisions.
  - A baseline for game-playing language models under a small compute
    budget.
- **Out of scope:**
  - Other board sizes, rule sets, or prompt formats; these are untested
    and very likely to fail.
  - Real-time play.
  - Any use where a wrong move has consequences beyond the game.
  - The model is not a general game-playing agent and does not "see" the
    board as an image.

## How it plays: the prompt

The prompt (prompt-v2, decisions D-018 and D-019) starts with the header
`GAME: TETRIS` and contains:

- the board as text;
- the column heights and hole count;
- the current and next piece;
- **every legal placement, numbered, with the result of making it**:
  lines cleared, holes, aggregate height, bumpiness, and a top-out flag.

```
CURRENT_PIECE: S
NEXT_PIECE: L

LEGAL_ACTIONS: rot=rotation, col=column, then the board after placing CURRENT_PIECE:
lines=lines cleared, holes=holes, height=sum of column heights, bump=bumpiness, TOP_OUT=game over.
1: rot=0 col=0 lines=0 holes=1 height=5 bump=3
2: rot=0 col=1 lines=0 holes=1 height=5 bump=4
...
```

The simulator computes those per-move outcomes. The model therefore
chooses among pre-scored options. It does not work out the result of
each placement itself. An earlier prompt without them (prompt-v1) did
not learn: 11% exact match against 50% for prompt-v2 in the same pilot
(D-018).

## How to use

Use the code from [github.com/Sreeyukth/blockmind-0.5b](https://github.com/Sreeyukth/blockmind-0.5b)
(`uv sync --extra train`). It builds the exact prompt and parses the
reply. A reply that does not parse, or names an illegal move, ends the
game as invalid; there is no fallback move.

```python
from blockmind.llm import HFPolicy
from blockmind.tetris import TetrisEnv

policy = HFPolicy("Qwen/Qwen2.5-0.5B-Instruct", adapter_path="path/to/sft_main_v2",
                  merge_adapter=True, prompt_version="prompt-v2")
env = TetrisEnv(max_pieces=500)
obs = env.reset(seed=123)
while True:
    (placement, reply), = policy.act_batch([obs])
    if placement is None or placement not in obs.legal_actions:
        break  # invalid reply
    result = env.step(placement)
    obs = result.observation
    if result.terminated or result.truncated:
        break
print(env.get_metrics())
```

To evaluate many games in parallel, use
`python -m blockmind.experiments.eval_llm`.

## Training data

All data comes from this project's simulator. No third-party or personal
data is used.

| | `sft_main_v2` | `sft_score` |
|---|---|---|
| Teacher | Lines teacher: 2-ply heuristic (lines, holes, height, bumpiness; weights tuned on TUNE seeds, D-008) | Score teacher: 2-ply search that keeps an open well and favours 4-line clears (D-024) |
| Games | 600 train seeds; 5% random moves for state variety | 240 games of the teacher's own play + 80 games driven by the lines teacher, labelled by the score teacher |
| Records available | 88,121 train / 8,947 val | 59,733 train / 5,639 val |
| Records trained on | 52,800 (one pass) | 24,000 |

Train and validation data come from separate seed ranges. None of them
overlap the DEV seeds used for development or the TEST seeds used once
for the final evaluation (D-007).

## Training procedure

- **Loss:** cross-entropy on the reply tokens only. Training used fp32
  weights with fp16 autocast on one Kaggle T4.
- **`sft_main_v2`:**
  - 3,300 steps × batch 16; lr 5e-4, cosine schedule, 3% warm-up.
  - Max length 1,408 tokens.
  - 4.3 GPU h of training (6.5 h including evaluation).
- **`sft_score`:**
  - Continues from `sft_main_v2`.
  - 1,500 steps × batch 16; lr 3e-4, cosine schedule.
  - 2.2 GPU h of training.
- **RL (GRPO) was also tried** (D-021 to D-023). It did not improve on
  SFT, with 193.7 against 197.5 lines on DEV, so neither adapter uses RL.

## Evaluation

- **Protocol (D-027):**
  - The first 100 TEST seeds (9,000,000–9,000,099), up to 500 pieces
    each.
  - Every agent played the same seeds, and the TEST seeds were used once.
  - LLMs ran with the LoRA merged, fp16, greedy decoding.
  - Every game was replayed from its recorded moves, and all 600 matched
    their records.
  - Results: [results/m5/m5_summary.md](../results/m5/m5_summary.md).

| Agent | Lines (± 95% CI) | Score (± 95% CI) | Pieces | Games lost |
|---|---|---|---|---|
| Random | 0.0 | 0 | 19.9 | 100 / 100 |
| Heuristic 1-ply (tuned) | 196.7 ± 0.4 | 21,858 ± 108 | 500 | 0 / 100 |
| Lines teacher (2-ply) | 198.3 ± 0.2 | 22,033 ± 81 | 500 | 0 / 100 |
| Score teacher (2-ply) | 193.6 ± 3.2 | 32,302 ± 677 | 496.2 | 1 / 100 |
| **BlockMind `sft_main_v2`** | **197.4 ± 0.3** | **22,676 ± 116** | **500** | **0 / 100** |
| BlockMind `sft_score` | 166.2 ± 10.5 | 25,376 ± 1,621 | 434.6 | 27 / 100 |

In 500 pieces the most lines possible is 200.

- **Paired comparisons (same seeds):**
  - `sft_main_v2` against the lines teacher: −0.9 ± 0.4 lines and
    +643 ± 145 score. It scored higher on 81 of 100 games because it
    makes a few more multi-line clears.
  - `sft_score` against `sft_main_v2`: +2,700 ± 1,643 score (higher on 78
    of 100) and −31.2 ± 10.4 lines.
  - In the 73 games it survives, `sft_score` averages 29,649 points.
- **Reply format:** 0 parse failures and 0 illegal moves in 93,458 model
  decisions.
- **Offline accuracy (`sft_main_v2`, 500 validation positions):**
  - 70.4% exact match with the teacher;
  - mean regret 0.85 in teacher-value units;
  - 74.8% of choices tie the teacher's best value.

### Long games (D-029, D-030)

A second test used 40 further TEST seeds (9,000,100–9,000,139) and 1,000
pieces, so at most 400 lines. Only `sft_main_v2` was run, with the same
protocol. All 200 games replay exactly from their recorded moves
([results/m5_long/m5_summary.md](../results/m5_long/m5_summary.md)).

| Agent | Lines (± 95% CI) | Score (± 95% CI) | Games lost |
|---|---|---|---|
| Heuristic 1-ply (tuned) | 396.3 ± 0.7 | 44,128 ± 225 | 0 / 40 |
| Lines teacher (2-ply) | 397.9 ± 0.4 | 44,442 ± 175 | 0 / 40 |
| Score teacher (2-ply) | 374.0 ± 23.6 | 62,842 ± 4,216 | 3 / 40 |
| **BlockMind `sft_main_v2`** | **392.9 ± 9.2** | **45,532 ± 1,099** | **1 / 40** |

`sft_main_v2` lost one game (it topped out after 563 pieces), on a seed
where both heuristics cleared about 397 lines. In the other 39 games it
averaged 397.7 lines, 0.2 below its teacher. It scored more than the
teacher on 36 of 40 seeds. There were 0 parse failures in 39,563
decisions.

Chart: [results/m5/m5_results.svg](../results/m5/m5_results.svg). Sample
boards: [results/m5/sample_trajectories.txt](../results/m5/sample_trajectories.txt).

## Limitations

- **It imitates and does not surpass.** `sft_main_v2` matches its teacher
  and does not beat it on lines. The heuristic needs no GPU, plays a
  500-piece game in about half a second on one CPU core (1-ply), and is
  the better choice where it can be used.
- **Most of the work is in the prompt.** The simulator scores every legal
  move before the model chooses, so the model never has to imagine where
  a piece lands. Without these features (prompt-v1) training failed. The
  results say nothing about whether a 0.5B model can plan from the raw
  board.
- **`sft_score` is fragile.** It learned the high-stack, open-well style
  but executes it less safely than its teacher: 27% lost games against
  1%. Small imitation errors are costly when the stack is kept high.
- **Narrow conditions.** It was tested only with rules-v1, a 10 × 20
  board and prompt-v2, in games of 500 and 1,000 pieces. Over 1,000
  pieces it lost 1 of 40 games where both heuristics lost none, so it
  is less reliably safe than the heuristics over long games. Nothing
  longer was tested. Over 5,000 pieces even the tuned 1-ply heuristic
  loses 13.5% of games, while the 2-ply teacher loses none.
- **Slow.** About 10 decisions per second on a T4 with 64 games in
  flight, so 100 games of 500 pieces took about 1.25 GPU hours.
- **Sample size.** 100 test games per agent. The confidence intervals
  above are normal approximations over games.

## Licences

- **Base model:** Qwen2.5-0.5B-Instruct is Apache-2.0
  ([licence](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE)).
  Adapters derived from it must keep its licence and notice.
- **Libraries:** transformers, peft and accelerate are Apache-2.0;
  PyTorch is BSD-3-Clause.
- **This project's code and adapters:** Apache-2.0 (`LICENSE`).
  `NOTICE` credits the base model.
- **Name:** Tetris® is a trademark of The Tetris Company. This project is
  independent and not affiliated with or endorsed by it. It is a
  simulator of the falling-block puzzle genre. The word appears in the
  prompt header (`GAME: TETRIS`) because the adapters were trained on
  that exact text, and in some module names (`blockmind.tetris`).

## Reproducibility

- **Code:** [github.com/Sreeyukth/blockmind-0.5b](https://github.com/Sreeyukth/blockmind-0.5b),
  at the commit that contains this card. Run
  `uv sync`, then `uv run pytest` (611 tests).
- **Library versions (Kaggle):** torch 2.11.0+cu130, transformers 5.26.0,
  peft 0.22.0, accelerate 1.16.0, Python 3.13.
- **Seeds:** all seed sets are fixed in `src/blockmind/seeds.py`. Data
  generation, subsampling and training use seed 0.
- **Commands:**
  - Training: `kaggle/run_sft.sh main_v2` and `kaggle/run_sft.sh score_sft`.
  - Final test: `kaggle/run_sft.sh m5_test`; long games:
    `kaggle/run_sft.sh m5_long`.
  - Baselines: `python -m blockmind.experiments.run_m5_baselines --allow-test-seeds`.
  - Report: `python -m blockmind.experiments.m5_report`.
- **Every decision and run** is logged in
  [docs/decisions.md](decisions.md) and
  [docs/experiment_log.md](experiment_log.md).
- **Known gaps:**
  - The training runs recorded `model_commit_hash: null`. The revision
    above is pinned from the Hub history, not from the run logs.
  - The released runs' `versions.json` records the default prompt
    version (`prompt-v1`) instead of the one used; `resolved_config.yaml`
    has the correct `prompt-v2`. The bug is fixed for future runs.
  - GPU training is not bit-for-bit deterministic. A retrain should land
    close to these numbers, not exactly on them.
  - Decoding is greedy, so evaluation is deterministic on given hardware.
    Across hardware it is close but not exact. Replaying 40 recorded DEV
    moves on a CPU in fp32 (the GPU runs used fp16), `sft_main_v2` chose
    the same move 40 of 40 times and `sft_score` 39 of 40.

## Compute

About 17.5 GPU hours on Kaggle T4s across the whole project, including
pilots, failed runs and evaluation (budget 20 h). The two released
adapters cost 6.5 h and 3.0 h; the final test cost 2.4 h and the
long-game test 1.0 h.

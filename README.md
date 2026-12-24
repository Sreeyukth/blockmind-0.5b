# BlockMind-0.5B

A study of how far a small language model (Qwen2.5-0.5B-Instruct) can
learn to play a falling-block puzzle game on a 20 GPU-hour budget, using
LoRA supervised fine-tuning (SFT) and an attempt at RL (GRPO).

The model reads the board as text and replies with the index of a legal
placement, as `{"action": N}`. Everything here can be rerun: a
deterministic simulator, fixed seed splits, logged decisions and runs,
and a final test on held-out games that were used once.

## Results

These come from the first 100 TEST seeds, at most 500 pieces per game.
200 lines is the maximum possible.

| Agent | Lines | Score | Games lost |
|---|---|---|---|
| Heuristic 1-ply (tuned, CPU) | 196.7 | 21,858 | 0 / 100 |
| Lines teacher (2-ply search, CPU) | 198.3 | 22,033 | 0 / 100 |
| Score teacher (2-ply search, CPU) | 193.6 | 32,302 | 1 / 100 |
| **BlockMind SFT** | **197.4** | **22,676** | **0 / 100** |
| BlockMind score-SFT | 166.2 | 25,376 | 27 / 100 |

- **The model matches its teacher. It does not beat simple code.** The
  prompt lists the outcome of every legal move. The model has learned
  roughly the weighting that a 1-ply heuristic applies to those numbers
  on a CPU.
- **GRPO did not improve on SFT** (decision D-023).
- **The score-seeking model** scores more on average but loses about
  1 game in 4.

The full table, the paired comparisons, a chart and sample games are in
[results/m5/](results/m5/m5_summary.md). The model card is
[docs/model_card.md](docs/model_card.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # install the project and test dependencies
uv run pytest    # 611 tests: simulator, agents, data, SFT, GRPO, evaluation
```

## Usage

Play with the simulator:

```python
from blockmind.tetris import TetrisEnv, render_observation

env = TetrisEnv(max_pieces=500)
obs = env.reset(seed=0)
print(render_observation(obs))
result = env.step(obs.legal_actions[0])   # a Placement(rotation, column)
print(result.lines_cleared, env.get_metrics())
```

To play with a trained adapter, see "How to use" in the
[model card](docs/model_card.md).

## How it was built

| Milestone | What | Where |
|---|---|---|
| M0/M1 | Game rules and a deterministic simulator | [docs/rules.md](docs/rules.md), `src/blockmind/tetris/` |
| M2 | Baseline agents, seed sets, heuristic tuning | `src/blockmind/agents/`, `results/m2/` |
| M3 | Teacher demonstrations, LoRA SFT, Kaggle T4 runner | `src/blockmind/data/`, `src/blockmind/training/`, `kaggle/` |
| M4 | GRPO, and a score-seeking teacher with continued SFT | `src/blockmind/rl/`, `results/m4/` |
| M5 | Final test on held-out seeds, replay-checked report | `src/blockmind/experiments/`, `results/m5/` |

Every choice, including the ones that failed, is recorded in
[docs/decisions.md](docs/decisions.md). GPU time per run is in
[docs/experiment_log.md](docs/experiment_log.md).

## Licence

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). The base model,
Qwen2.5-0.5B-Instruct, is also Apache-2.0.

Tetris® is a trademark of The Tetris Company. This project is independent
and not affiliated with or endorsed by it. The word appears in some
module names and in the prompt header, which the adapters were trained
on.

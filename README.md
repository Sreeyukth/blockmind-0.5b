# BlockMind-0.5B

An experiment in teaching a small language model (Qwen2.5-0.5B-Instruct) to
choose Tetris placements, using supervised fine-tuning (SFT) and then GRPO.
The full plan is in [BLOCKMIND_PROJECT_PLAN.md](BLOCKMIND_PROJECT_PLAN.md).

**Status:** M0 (specification) and M1 (deterministic simulator). There is no
model training yet.

## Setup

Requires [uv](https://docs.astral.sh/uv/). The project uses Python 3.11 to
match Kaggle.

```bash
uv sync          # creates .venv and installs the project and pytest
uv run pytest    # runs the simulator test suite
```

## Usage

```python
from blockmind.tetris import TetrisEnv, render_observation

env = TetrisEnv(max_pieces=500)
obs = env.reset(seed=0)
print(render_observation(obs))

action = obs.legal_actions[0]   # a Placement(rotation, column)
result = env.step(action)
print(result.lines_cleared, result.terminated, env.get_metrics())
```

## Documents

- [docs/rules.md](docs/rules.md): exact game rules and the simulator interface (`rules-v1`).
- [docs/decisions.md](docs/decisions.md): decision log.
- [docs/experiment_log.md](docs/experiment_log.md): experiments and GPU time.

## Layout

```text
src/blockmind/tetris/   pieces, board mechanics, environment, text rendering
tests/                  simulator tests
configs/                environment and, later, training configs
docs/                   rules, decisions, experiment log
data/ runs/ results/    generated outputs (not committed)
```

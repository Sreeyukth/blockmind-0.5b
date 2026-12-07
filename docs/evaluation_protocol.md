# Evaluation protocol and baseline agents (M2)

Version: `eval-v1` (2026-12-07). Seed sets and metrics are fixed. Any change
gets an entry in `docs/decisions.md`.

## 1. Seed sets (`blockmind.seeds`)

All sets are disjoint integer ranges. Each seed is one game: `env.reset(seed)`.

| Name | Range | Purpose |
|---|---|---|
| `TUNE_SEEDS` | `range(100_000, 100_200)` | Heuristic weight tuning only |
| `DEV_SEEDS` | `range(200_000, 201_000)` | Development: baseline reports, model selection, hyperparameters |
| `DATA_TRAIN_SEEDS` | `range(1_000_000, 2_000_000)` | Teacher demonstrations, SFT train split (M3) |
| `DATA_VAL_SEEDS` | `range(3_000_000, 3_100_000)` | SFT validation split (M3) |
| `TEST_SEEDS` | `range(9_000_000, 9_001_000)` | **Final held-out evaluation only.** Do not use before M5. |

`blockmind.seeds.check_disjoint()` raises `AssertionError` if any two sets
overlap. `SEED_SETS: dict[str, range]` maps the names above to their ranges.

## 2. Agent interface (`blockmind.agents`)

```python
class Agent(Protocol):
    name: str
    def reset(self, seed: int) -> None: ...          # called once per game, before the first act()
    def act(self, obs: Observation) -> Placement: ...  # must return a member of obs.legal_actions
```

An agent sees **only** the `Observation`: the visible board, the current
piece, 1 next piece and the legal actions. It never sees the environment,
the RNG or later pieces. This is the same information the language model
gets.

### Placement simulation (`blockmind.tetris.simulate`)

```python
simulate(board: tuple[str, ...], piece: str, placement: Placement) -> SimResult
SimResult fields (frozen dataclass): board: tuple[str, ...]  # 20 visible rows after lock + clear
                                     lines_cleared: int
                                     topped_out: bool         # rules §6
```

It raises `IllegalActionError` if `placement` is not in the legal list for
`piece` on `board`. For any reachable state, `simulate(obs.board,
obs.current_piece, a)` must match `env.step(a)`: the same board, lines
cleared and `topped_out == terminated`.

### A. `RandomAgent(seed_offset: int = 0)`

On `reset(seed)` it creates `random.Random(seed + seed_offset)` and then
returns `rng.choice(obs.legal_actions)`. The same seed always gives the same
choices.

### B. `HeuristicAgent(weights: HeuristicWeights = DEFAULT_WEIGHTS, lookahead: bool = False)`

```python
HeuristicWeights(lines: float, holes: float, aggregate_height: float, bumpiness: float)  # frozen dataclass
value(sim) = w.lines * lines_cleared - w.holes * holes - w.aggregate_height * aggregate_height
             - w.bumpiness * bumpiness          # features of sim.board, rules §9
```

- Placements where `topped_out` is true get value `-inf`.
- `lookahead=False`: the agent picks the legal action with the highest
  value.
- `lookahead=True`: it searches 2 plies using the visible next piece. The
  value of action `a` is the best combined value over the next piece's
  placements on the board after `a`. Lines are summed over both
  placements, and the other features are taken from the final board.
  Follow-up placements that top out are skipped. If every follow-up tops
  out, or `a` itself tops out, the value is `-inf`.
- Ties go to the first action in `obs.legal_actions` order. If every
  action is `-inf`, the agent returns `obs.legal_actions[0]`.
- `DEFAULT_WEIGHTS` = `(lines=0.760666, holes=0.35663, aggregate_height=0.510066, bumpiness=0.184483)`.
  These are a published starting point (Yiyuan Lee, 2013). They are
  **re-tuned on `TUNE_SEEDS`** before being used as the teacher. The tuned
  weights and the procedure go in `docs/decisions.md`.

## 3. Evaluation runner (`blockmind.evaluation`)

```python
evaluate(make_agent: Callable[[], Agent], seeds: Iterable[int], max_pieces: int,
         workers: int = 1) -> EvalReport
```

- For each seed: `env = TetrisEnv(max_pieces=max_pieces)`, `agent.reset(seed)`,
  `obs = env.reset(seed)`, then step until terminated or truncated.
- If `act` returns an action that is not legal, or raises an error, the game
  records an **invalid action** and ends at once as a game over
  (`invalid_action=True`, `game_over=True`). This applies to the language
  model later. The baseline agents should never trigger it.
- Results must not depend on `workers`. Games come back in the order the
  seeds were given, not sorted.
- `make_agent()` is called once per game, in the worker process, and then
  `agent.reset(seed)` is called. `make_agent` must be picklable when
  `workers > 1`: a class or a `functools.partial`, not a lambda.
- An invalid action is **not** added to `actions`, and it is not applied to
  the game.
- An empty `seeds` raises `ValueError`.

`EvalReport` fields:
- `games: list[GameRecord]`. Each `GameRecord` holds `seed`,
  `pieces_placed`, `lines_cleared`, `score`, `game_over`, `invalid_action`,
  `final_holes`, `final_aggregate_height`, `final_bumpiness`,
  `final_max_height` and `actions` (a list of `(rotation, column)` tuples).
- `summary: dict`. For each of `pieces_placed`, `lines_cleared` and `score`
  it gives `mean`, `std` (population, ddof=0), `ci95` (1.96·std/√n),
  `min`, `median` and `max`. It also gives `game_over_rate`,
  `invalid_action_rate`, `n_games`, `max_pieces` and `agent`.
- `to_json(path)` writes the summary, the per-game records (with actions),
  `rules_version` and `eval_version`.

Primary metrics: mean lines cleared, mean score, mean pieces placed and the
game-over rate at the fixed horizon `max_pieces`. Report the mean ± the 95%
confidence interval over seeds.

## 4. M2 benchmark settings

- Weight tuning uses `TUNE_SEEDS` only.
- Reported baselines use `DEV_SEEDS`.
- Comparison horizon: `max_pieces = 500` for every agent, including the
  language models later, on all 1,000 `DEV_SEEDS` (see D-009).
- Teacher-strength horizon: `max_pieces = 5000` on a subset of `DEV_SEEDS`,
  for the heuristics only.
- The final M5 evaluation uses `TEST_SEEDS` with the same 500-piece horizon.

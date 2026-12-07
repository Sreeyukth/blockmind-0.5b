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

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

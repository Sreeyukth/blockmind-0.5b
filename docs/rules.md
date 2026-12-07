# BlockMind Tetris rules and interface specification

Version: `rules-v1` (2026-12-07). These rules are fixed for training and
evaluation. Any change gets a new version string and an entry in
`docs/decisions.md`.

## 1. Board

- 10 columns × 20 visible rows, plus **4 hidden rows** above the visible
  area. The full grid is 10 × 24.
- Coordinates are `(row, col)`. Row 0 is the **top** row of the full grid,
  and row 23 is the bottom. Rows 0–3 are hidden. Rows 4–23 are visible.
  Column 0 is the leftmost column.
- Each cell is empty or occupied. Piece identity is not stored once a piece
  has locked.

## 2. Pieces

There are seven tetrominoes. Spawn orientation (rotation 0) is drawn below,
with `#` for a filled cell:

```text
I: ####      O: ##      T: .#.     S: .##     Z: ##.     J: #..     L: ..#
                ##         ###        ##.        .##        ###        ###
```

- Rotation `r` (0–3) is rotation 0 turned 90° clockwise `r` times.
- Each rotated shape is then **normalised**: shifted so its smallest row
  offset and smallest column offset are both 0.
- Example: T at rotation 1 is `#. / ## / #.`, with offsets
  `(0,0),(1,0),(1,1),(2,0)`.
- Distinct shapes per piece: O has 1, I/S/Z have 2, T/J/L have 4. Rotations
  that produce the same normalised shape count as duplicates (see §4).

## 3. Placement model (drop-only)

An action is a **placement** `(rotation, column)`. `column` is the leftmost
column of the normalised shape. The piece starts with its top cell in row 0
of the full grid at that column. It then falls straight down, one row at a
time, until moving down once more would overlap an occupied cell or leave
the bottom of the grid. It locks there.

The model has no horizontal moves during the fall, no soft-drop tucks, no
spins, no wall kicks, no hold and no gravity timing. These are deliberate
simplifications (see `docs/decisions.md`, D-002).

A placement is **in bounds** when `0 <= column` and
`column + shape_width <= 10`. The top-out rule (§6) keeps the hidden rows
empty whenever a new piece is being placed. So every in-bounds placement
can be reached, and the piece can always start at row 0.

## 4. Legal actions

`get_legal_actions()` returns the in-bounds placements for the current
piece, with duplicates removed and sorted:

1. Enumerate rotations `0..3`. For each, enumerate `column = 0 ..
   10 - shape_width`.
2. Two placements are **duplicates** if they would lock the piece into
   exactly the same set of cells. Only the first one in `(rotation, column)`
   order is kept.
3. The list is sorted ascending by `(rotation, column)`.

Expected counts on any board: O = 9, I = 17, S = 17, Z = 17, T = 34,
J = 34, L = 34.

`step()` accepts **only** placements that appear in the current legal
action list. Anything else, including a duplicate that was removed (for
example O at rotation 1), raises `IllegalActionError`, and the game state
stays unchanged.

## 5. Line clearing and scoring

- After a piece locks, every full row (all 10 cells occupied) is removed.
  The rows above it shift down, and empty rows are added at the top.
  Clearing rows that aren't adjacent works the same way.
- Points for one placement depend on how many rows it cleared:
  0 → 0, 1 → 100, 2 → 300, 3 → 500, 4 → 800.
- There are no levels, combos, back-to-back bonuses or drop points.

## 6. Top-out (game over)

The rules are applied in this order: the piece locks, full rows clear, then
the game is **terminated** if any cell in the hidden rows (0–3) is
occupied. Line clears happen first, so a placement that sticks into the
hidden rows but clears enough lines to come back down is not a top-out.

The terminating placement still counts: its points and lines are added,
and `pieces_placed` goes up by one. After termination, `step()` raises
`GameOverError`. `get_legal_actions()` and `Observation.legal_actions` are
empty once the episode is over (terminated or truncated). The current and
next pieces are still drawn, so the bag order stays deterministic.

## 7. Piece generator

- 7-bag: the 7 piece letters, starting in the order `I O T S Z J L`, are
  shuffled with `random.Random(seed).shuffle`. The bag is used up in order.
  Each new bag again starts from the order `I O T S Z J L` and is shuffled
  with the same RNG. It is appended when fewer than 2 pieces are queued.
- The RNG is created once per `reset(seed)` and is part of the game state.
- **Visibility:** the current piece and **1 next piece**. No hold.

## 8. Episode horizon

`TetrisEnv(max_pieces=None)`: when set, an episode is **truncated** (not
terminated) once `pieces_placed == max_pieces`. After truncation, `step()`
raises `GameOverError`. If the placement that reaches `max_pieces` also tops
out, the result is `terminated=True, truncated=False`: a top-out always takes
priority. Truncation is for fixed-horizon evaluation. It is not a game
rule.

## 9. Board features (used in metrics)

All features are computed on the **visible** rows (4–23) after clearing.

- **Column height:** `20 - r` where `r` is the visible-row index (0–19, top
  to bottom) of the topmost occupied cell in that column. An empty column
  has height 0.
- **Aggregate height:** the sum of all 10 column heights.
- **Max height:** the largest column height.
- **Holes:** empty cells that have at least one occupied cell above them in
  the same column.
- **Bumpiness:** `sum(|h[c] - h[c+1]|)` for `c = 0..8`.

## 10. Python interface (`blockmind.tetris`)

```python
from blockmind.tetris import (
    TetrisEnv, Placement, StepResult, Observation,
    IllegalActionError, GameOverError,
    PIECES, piece_shape, board_features, render_observation,
)

PIECES == ("I", "O", "T", "S", "Z", "J", "L")

piece_shape(piece: str, rotation: int) -> tuple[tuple[int, int], ...]
    # normalised (row, col) offsets, sorted ascending

Placement(rotation: int, column: int)     # frozen dataclass, hashable, ordered

env = TetrisEnv(max_pieces: int | None = None)
env.reset(seed: int) -> Observation
env.get_observation() -> Observation
env.get_legal_actions() -> list[Placement]
env.step(action: Placement) -> StepResult
env.get_metrics() -> dict
env.clone() -> TetrisEnv                  # deep, independent copy incl. RNG state
env.set_board(rows: list[str]) -> None    # testing/analysis: 20 visible rows of '.'/'#'
                                          # (top to bottom); hidden rows cleared;
                                          # metrics unchanged; current/next pieces unchanged
env.set_pieces(current: str, next_piece: str) -> None   # testing only; RNG untouched

Observation fields (frozen dataclass):
    board: tuple[str, ...]          # 20 visible rows, top to bottom, '.' empty '#' filled
    current_piece: str
    next_piece: str
    legal_actions: tuple[Placement, ...]
    pieces_placed: int
    score: int
    lines_cleared: int

StepResult fields (frozen dataclass):
    observation: Observation
    lines_cleared: int              # by this placement
    score_delta: int                # by this placement
    terminated: bool                # top-out
    truncated: bool                 # max_pieces reached
    info: dict

get_metrics() keys:
    score, lines_cleared, pieces_placed, holes, aggregate_height,
    bumpiness, max_height, game_over (bool, True if terminated), truncated (bool)

board_features(rows: list[str] | tuple[str, ...]) -> dict
    # keys: column_heights (list[int]), aggregate_height, max_height, holes, bumpiness
    # input: 20 visible rows, top to bottom
```

Calling `step`, `get_observation`, `get_legal_actions`, `get_metrics`,
`set_board` or `set_pieces` before `reset` raises `RuntimeError`. `set_board`
raises `ValueError` unless it gets exactly 20 rows of 10 characters, each `.`
or `#`. `set_pieces` raises `ValueError` for an unknown piece letter. A
`step()` after the episode is over raises `GameOverError`, whatever action
is passed.

## 11. Determinism

The same `seed` with the same sequence of actions must give an identical
trajectory: the same observations, rewards, flags and metrics at every step.
`clone()` must give a copy whose future (pieces and results) is identical to
the original under identical actions, and changing the clone must leave the
original unchanged.

## 12. Text observation (preview of the model input, finalised in M3)

```text
GAME: TETRIS
BOARD_WIDTH: 10
BOARD_HEIGHT: 20

BOARD:
<20 rows of . and #>

CURRENT_PIECE: T
NEXT_PIECE: I

LEGAL_ACTIONS:
1: rotation=0, column=0
2: rotation=0, column=1
...

Choose exactly one legal action ID.
```

Action IDs start at 1 and follow the order of the legal action list. The
model answers `{"action": <id>}`. The prompt format and action ordering are
decided in M3. M1 only provides `render_observation(obs) -> str`.

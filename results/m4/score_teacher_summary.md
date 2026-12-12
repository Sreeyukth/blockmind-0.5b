# Score-seeking teacher check (M4 step 1, 2026-12-09, CPU only)

Why: on 500-piece games lines are capped at 200 (2,000 cells / 10), and SFT already clears
197.5. Score is where the room is: a 4-line clear pays 800 vs 4 × 100 for single clears.

Agent: `blockmind.agents.score_agent.ScoreAgent`, 2-ply on the visible next piece, well in
column 9, quadratic height penalty above `safe_height` (D-024).

Selected weights (candidate 17 of 49, best on the 100 confirm seeds):
tetris 9.349, small_clear −0.577, holes 3.64, bumpiness 0.111, aggregate_height 0.06,
well_blocked 0.459, ready_rows 0.234, danger 2.507, safe_height 8.

Tuning: random search, 49 candidates, TUNE seeds 100000–100047 (search) and 100100–100199
(confirm top 4). Objective mean score, 500 pieces. Best confirm: 32,680 score, 1% game over.

## DEV games (500 pieces)

| Agent | DEV50 score | DEV100 score | DEV100 lines | Game over (DEV100) |
|---|---|---|---|---|
| SFT main v2 (model) | 22,738 | 22,708 | 197.4 | 0 |
| Lines teacher, 2-ply (current teacher) | 22,092 | 22,088 | 198.4 | 0 |
| **Score teacher, 2-ply** | **32,400** | **32,719** | 195.0 | 1 |

Score teacher vs SFT, same seeds: +10,011 mean on DEV100, higher on 99 of 100 games.

## Move agreement with the lines teacher (TUNE 100100–100115, 8,000 states each)

- States the lines teacher visits: 73.6% same move.
- States the score teacher visits: 65.2% same move.
- 4-line clears per game: lines teacher 0.1, score teacher 24.4.

Verdict: GO. A model that learns this teacher has about 10,000 points (+44%) of headroom.

# M5 final evaluation: 40 TEST_SEEDS (9,000,100–9,000,139), 1,000 pieces (D-029)

All games replayed from their recorded actions; replayed lines and score match every record.

| Agent | Lines (mean ± 95% CI) | Score (mean ± 95% CI) | Pieces | Game over | Invalid | 4-line clears / game | Points / line | Final max height | Final holes |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0.0 ± 0.0 | 0 ± 0 | 20.5 | 100% | 0% | 0.0 | 0 | 20.0 | 68.2 |
| Heuristic 1-ply (tuned) | 396.3 ± 0.7 | 44,128 ± 225 | 1000.0 | 0% | 0% | 0.8 | 111 | 5.6 | 2.4 |
| Lines teacher (2-ply heuristic) | 397.9 ± 0.4 | 44,442 ± 175 | 1000.0 | 0% | 0% | 0.4 | 112 | 3.5 | 0.8 |
| Score teacher (2-ply) | 374.0 ± 23.6 | 62,842 ± 4,216 | 949.7 | 8% | 0% | 51.4 | 168 | 7.9 | 3.0 |
| BlockMind SFT (main) | 392.9 ± 9.2 | 45,532 ± 1,099 | 989.1 | 2% | 0% | 1.2 | 116 | 4.4 | 1.4 |

## Paired comparisons (same seeds)

| A − B | Metric | Mean difference ± 95% CI | Seeds A higher / equal / B higher |
|---|---|---|---|
| BlockMind SFT (main) − Lines teacher (2-ply heuristic) | lines cleared | -5.0 ± 9.2 | 14 / 7 / 19 |
| BlockMind SFT (main) − Lines teacher (2-ply heuristic) | score | +1,090.0 ± 1,104.5 | 36 / 1 / 3 |

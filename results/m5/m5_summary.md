# M5 final evaluation: 100 TEST_SEEDS (9,000,000–9,000,099), 500 pieces (D-027)

All games replayed from their recorded actions; replayed lines and score match every record.

| Agent | Lines (mean ± 95% CI) | Score (mean ± 95% CI) | Pieces | Game over | Invalid | 4-line clears / game | Points / line | Final max height | Final holes |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0.0 ± 0.0 | 0 ± 0 | 19.9 | 100% | 0% | 0.0 | 0 | 20.0 | 67.5 |
| Heuristic 1-ply (tuned) | 196.7 ± 0.4 | 21,858 ± 108 | 500.0 | 0% | 0% | 0.4 | 111 | 5.4 | 1.9 |
| Lines teacher (2-ply heuristic) | 198.3 ± 0.2 | 22,033 ± 81 | 500.0 | 0% | 0% | 0.1 | 111 | 3.4 | 0.4 |
| Score teacher (2-ply) | 193.6 ± 3.2 | 32,302 ± 677 | 496.2 | 1% | 0% | 25.7 | 167 | 6.9 | 1.6 |
| BlockMind SFT (main) | 197.4 ± 0.3 | 22,676 ± 116 | 500.0 | 0% | 0% | 0.6 | 115 | 4.4 | 1.3 |
| BlockMind score-SFT | 166.2 ± 10.5 | 25,376 ± 1,621 | 434.6 | 27% | 0% | 13.7 | 153 | 11.4 | 4.1 |

## Paired comparisons (same seeds)

| A − B | Metric | Mean difference ± 95% CI | Seeds A higher / equal / B higher |
|---|---|---|---|
| BlockMind SFT (main) − Lines teacher (2-ply heuristic) | lines cleared | -0.9 ± 0.4 | 22 / 23 / 55 |
| BlockMind SFT (main) − Lines teacher (2-ply heuristic) | score | +643.0 ± 145.2 | 81 / 4 / 15 |
| BlockMind score-SFT − Score teacher (2-ply) | lines cleared | -27.4 ± 11.1 | 28 / 6 / 66 |
| BlockMind score-SFT − Score teacher (2-ply) | score | -6,926.0 ± 1,790.4 | 10 / 0 / 90 |
| BlockMind score-SFT − BlockMind SFT (main) | lines cleared | -31.2 ± 10.4 | 7 / 4 / 89 |
| BlockMind score-SFT − BlockMind SFT (main) | score | +2,700.0 ± 1,642.6 | 78 / 0 / 22 |

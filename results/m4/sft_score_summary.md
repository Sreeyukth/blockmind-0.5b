# Continued SFT on the score teacher (Kaggle notebook v8, 2026-12-10, D-025/D-026)

Start: SFT main v2 adapter. 1,500 steps × 16 on score-teacher labels, lr 3e-4 cosine.
GPU time 3.0 h (training 2.24 h). Peak memory 12.2 GiB.

## Held-out positions (score_val, 500, labels = score teacher)

| Model | Exact match | Mean regret (score-teacher units) | Invalid |
|---|---|---|---|
| SFT main v2 (start) | 62.8% | 4.09 | 0% |
| SFT + score SFT | 67.2% | 3.12 | 0% |

On the old lines-teacher val500 the new model matches 64.6% (was 70.4%), as expected.
Eval loss: 0.174 (step 375) → 0.130 (step 1,500).

## DEV games (same 50 seeds 200000–200049, 500 pieces)

| Model | Score | Lines | Pieces | Game over | Final holes | Final max height |
|---|---|---|---|---|---|---|
| SFT main v2 | 22,738 | 197.5 | 500.0 | 0 / 50 | 1.08 | 4.42 |
| SFT + score SFT | **26,836** | 177.9 | 463.4 | **10 / 50** | 4.24 | 10.58 |
| Score teacher (2-ply) | 32,400 | 194.2 | — | 1 / 50 | — | — |

- Score vs SFT, same seeds: +4,098 (+18%), higher on 43 of 50, lower on 7.
- Score per line 151 (SFT about 115): it does build 4-line clears.
- Games not lost: mean score 29,533.
- Lost games end at 98–500 pieces; losing costs both lines and score.

Verdict: higher score, but far less safe. Mixed on the plan's primary metrics
(score up; lines, pieces and game-over rate worse).

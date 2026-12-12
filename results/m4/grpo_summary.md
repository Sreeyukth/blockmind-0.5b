# M4 GRPO summary (Kaggle notebook v7, 2026-12-09)

Same SFT starting point (`sft_main_v2`, prompt-v2). GRPO: 240 steps, 4 states × 8 samples,
lr 3e-5, β 0.04, unscaled advantages, reward = 3-piece 1-ply rollout (D-021).

## Held-out positions (val500)

| Model | Exact match | Mean regret | Best-score rate | Invalid |
|---|---|---|---|---|
| SFT main v2 | 70.4% | 0.85 | — | 0% |
| SFT + GRPO | 70.6% | 0.838 | 76.2% | 0% |

## DEV games (same 50 seeds 200000–200049, 500 pieces)

| Model | Lines | Score | Game over | Final holes | Final max height |
|---|---|---|---|---|---|
| SFT main v2 | 197.50 | 22,738 | 0 / 50 | 1.08 | 4.42 |
| SFT + GRPO | 193.74 | 21,804 | 2 / 50 | 2.10 | 5.96 |

Per-seed score: GRPO higher on 9 seeds, lower on 39. Without the two game-overs
(seeds 200009, 200025): 196.7 vs 197.5 lines.

## Training signal

- Eval reward on 64 held-out states: −26.25 (step 0) → −26.37 (step 240); flat.
- Eval teacher match: 70.3% → 68.8%.
- Training reward: −38.5 (steps 1–40) → −30.8 (steps 201–240).
- Groups with any reward variance: 78% → 27%. Distinct actions per group: 2.6 → 1.4.
  Entropy proxy: 0.15 → 0.075. The policy sharpened on its own choices.
- KL to the SFT model peaked around 0.05.
- 2 of 240 steps had a non-finite gradient; the fp16 grad scaler skipped those updates.
- Peak GPU memory 5.0 GiB.

GPU time: pilot 0.22 h, main 1.01 h, eval 0.74 h (1.97 h total).

Verdict: GRPO did not beat SFT. SFT main v2 stays the model for M5 (D-023).

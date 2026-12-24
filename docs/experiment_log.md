# Experiment log

| Date | Milestone | What | Command | GPU time | Result |
|---|---|---|---|---|---|
| 2026-12-07 | M0/M1 | Simulator + tests (CPU only) | `uv run pytest` | 0 h | see M1 report |

GPU hours used so far: **0 / 20**.
| 2026-12-07 | M2 | Heuristic weight tuning, TUNE_SEEDS (CPU) | `python -m blockmind.experiments.tune_heuristic` | 0 h | D-008; 12 min CPU |
| 2026-12-07 | M2 | Baseline benchmark, DEV_SEEDS (CPU) | `python -m blockmind.experiments.run_baselines` | 0 h | results/m2/baselines_summary.md |
| 2026-12-07 | M3 | Demonstrations: 2-ply teacher, ε=0.05, 600 train / 60 val seeds (CPU) | `python -m blockmind.data.generate ...` | 0 h | 88,121 / 8,947 records, 0 invalid |
| 2026-12-07 | M3 | Overfit test #1 on Mac (64 records, batch 16) | `python -m blockmind.training.sft --config configs/sft_overfit.yaml` | 0 h | stopped: ran out of RAM, swapping |
| 2026-12-07 | M3 | Overfit test #2 on Mac (32 records, 80 steps, MPS) | same, smaller config | 0 h | 22 min; loss 0.26–0.30; exact match 28%; not passed (D-013) |
| 2026-12-08 | M3 | Kaggle T4 #1: overfit (notebook v1) | `kaggle/kernel_main.py` MODES=[overfit] | 0.03 h | crashed under DataParallel (D-015) |
| 2026-12-08 | M3 | Kaggle T4 #2: overfit + pilot (notebook v2) | MODES=[overfit, pilot] | ~0.37 h | both out of GPU memory in full-vocab loss (D-016) |
| 2026-12-08 | M3 | Kaggle T4 #3: overfit + pilot (notebook v3, D-016) | MODES=[overfit, pilot] | ~0.35 h | overfit 81% exact; pilot val exact 9.2% < piece-prior 13%; main on hold (D-017) |
| 2026-12-08 | M3 | Kaggle T4 #4: prompt A/B pilots (notebook v4, D-018) | MODES=[pilot_v2, pilot_v1long] | ~1.6 h | v2 exact 49.6%, regret 2.11; v1 11.4% (flat); main on v2 (D-019) |
| 2026-12-09 | M3 | Kaggle T4 #5: main SFT on prompt-v2 (notebook v5, D-019) | MODES=[main_v2] | 6.49 h | val exact 70.4%, regret 0.85; DEV 197.4 lines, 0 game over (D-020) |
| 2026-12-09 | M4 | Reward-design CPU experiments (headroom, MC agents, horizon sweep) | scratch scripts on `blockmind.rl.rollout` | 0 h | 20-piece reward exploitable; horizon 3 chosen (D-021) |
| 2026-12-09 | M4 | GRPO smoke test on Mac (real SFT adapter, 2 steps) | `python -m blockmind.rl.grpo --override steps=2 ...` | 0 h | valid 1.0, all groups with signal; pipeline OK (D-021) |
| 2026-12-09 | M4 | Kaggle T4 #6: GRPO pilot+main+eval (notebook v6) | MODES=[grpo_pilot, grpo_main, grpo_eval] | ~0.27 h | out of memory at step 1; main skipped by gate (D-022) |
| 2026-12-09 | M4 | Kaggle T4 #7: GRPO pilot+main+eval (notebook v7, D-022) | MODES=[grpo_pilot, grpo_main, grpo_eval] | 1.97 h | val exact 70.6%, regret 0.838; DEV50 193.7 lines, 2 game over vs SFT 197.5 / 0; no gain (D-023) |
| 2026-12-10 | M4 | Score-seeking teacher: tuning on TUNE (49 candidates) + DEV100 check (CPU) | `ScoreAgent` scratch tuner | 0 h | DEV100 score 32,719 vs SFT 22,708, 1 game over; GO (D-024) |
| 2026-12-10 | M4 | Score-teacher demonstrations: 240 own-play + 80 lines-driven train seeds, 30 val seeds (CPU) | `python -m blockmind.data.generate --teacher score2ply ...` | 0 h | 59,733 train / 5,639 val, 0 invalid (D-025) |
| 2026-12-10 | M4 | Kaggle T4 #8: continued SFT on score teacher (notebook v8, D-025) | MODES=[score_sft] | 3.0 h | score_val exact 62.8%→67.2%; DEV50 score 26,836 vs 22,738, but 10/50 game over (D-026) |
| 2026-12-11 | M5 | Baselines on the first 100 TEST_SEEDS (CPU) | `python -m blockmind.experiments.run_m5_baselines --allow-test-seeds` | 0 h | lines teacher 198.3 / 22,033; score teacher 193.6 / 32,302 (D-028) |
| 2026-12-11 | M5 | Kaggle T4 #9: final test of SFT main v2 + score SFT, 100 TEST_SEEDS (notebook v9, D-027) | MODES=[m5_test] | 2.37 h | SFT 197.4 lines, 22,676, 0 lost; score SFT 166.2 lines, 25,376, 27 lost (D-028) |
| 2026-12-24 | M5+ | Long-game baselines on TEST_SEEDS[100:140], 1,000 pieces (CPU, D-029) | `python -m blockmind.experiments.run_m5_baselines --allow-test-seeds --seed-offset 100 --n 40 --max-pieces 1000` | 0 h | 1-ply 396.3 / 44,128; lines teacher 397.9 / 44,442, 0 lost; score teacher 374.0 / 62,842, 3 of 40 lost |
| 2026-12-24 | M5+ | Kaggle T4 #10: long-game test of SFT main v2, TEST_SEEDS[100:140], 1,000 pieces (notebook v10, D-029) | MODES=[m5_long] | 0.98 h | 392.9 lines, 45,532; 1 of 40 lost (seed 9,000,130 at 563 pieces); 39 survivors 397.7 lines (D-030) |

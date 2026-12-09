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

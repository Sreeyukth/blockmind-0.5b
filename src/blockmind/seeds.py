"""Fixed, disjoint seed sets (docs/evaluation_protocol.md §1). Do not edit without a decisions.md entry."""

from __future__ import annotations

TUNE_SEEDS = range(100_000, 100_200)
DEV_SEEDS = range(200_000, 201_000)
DATA_TRAIN_SEEDS = range(1_000_000, 2_000_000)
DATA_VAL_SEEDS = range(3_000_000, 3_100_000)
TEST_SEEDS = range(9_000_000, 9_001_000)  # final held-out evaluation only (M5)

SEED_SETS: dict[str, range] = {
    "TUNE_SEEDS": TUNE_SEEDS,
    "DEV_SEEDS": DEV_SEEDS,
    "DATA_TRAIN_SEEDS": DATA_TRAIN_SEEDS,
    "DATA_VAL_SEEDS": DATA_VAL_SEEDS,
    "TEST_SEEDS": TEST_SEEDS,
}


def check_disjoint() -> None:
    items = sorted(SEED_SETS.items(), key=lambda kv: kv[1].start)
    for (a_name, a), (b_name, b) in zip(items, items[1:]):
        assert a.step == 1 and b.step == 1
        assert a.stop <= b.start, f"{a_name} overlaps {b_name}"


check_disjoint()

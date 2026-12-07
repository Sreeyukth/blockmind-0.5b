"""M2 seed sets (docs/evaluation_protocol.md section 1)."""

from itertools import combinations

import pytest

from blockmind import seeds as seeds_module
from blockmind.seeds import (
    DATA_TRAIN_SEEDS,
    DATA_VAL_SEEDS,
    DEV_SEEDS,
    SEED_SETS,
    TEST_SEEDS,
    TUNE_SEEDS,
    check_disjoint,
)

EXPECTED = {
    "TUNE_SEEDS": range(100_000, 100_200),
    "DEV_SEEDS": range(200_000, 201_000),
    "DATA_TRAIN_SEEDS": range(1_000_000, 2_000_000),
    "DATA_VAL_SEEDS": range(3_000_000, 3_100_000),
    "TEST_SEEDS": range(9_000_000, 9_001_000),
}


def test_seed_sets_names_exactly_the_table():
    assert set(SEED_SETS) == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_seed_set_range_exact(name):
    got = SEED_SETS[name]
    assert isinstance(got, range)
    assert got == EXPECTED[name]
    assert (got.start, got.stop, got.step) == (
        EXPECTED[name].start,
        EXPECTED[name].stop,
        1,
    )


def test_module_level_names_match_seed_sets():
    assert TUNE_SEEDS == SEED_SETS["TUNE_SEEDS"]
    assert DEV_SEEDS == SEED_SETS["DEV_SEEDS"]
    assert DATA_TRAIN_SEEDS == SEED_SETS["DATA_TRAIN_SEEDS"]
    assert DATA_VAL_SEEDS == SEED_SETS["DATA_VAL_SEEDS"]
    assert TEST_SEEDS == SEED_SETS["TEST_SEEDS"]


def test_set_sizes():
    assert len(TUNE_SEEDS) == 200
    assert len(DEV_SEEDS) == 1000
    assert len(DATA_TRAIN_SEEDS) == 1_000_000
    assert len(DATA_VAL_SEEDS) == 100_000
    assert len(TEST_SEEDS) == 1000


def test_check_disjoint_passes_on_the_real_sets():
    # Must not raise (and returns nothing meaningful).
    check_disjoint()


def _overlap(a: range, b: range) -> bool:
    return a.start < b.stop and b.start < a.stop


def test_all_pairs_disjoint_independent_check():
    for (n1, r1), (n2, r2) in combinations(SEED_SETS.items(), 2):
        assert not _overlap(r1, r2), f"{n1} overlaps {n2}"


@pytest.mark.parametrize("name", [n for n in EXPECTED if n != "TEST_SEEDS"])
def test_test_seeds_do_not_overlap_any_other_set(name):
    assert not _overlap(TEST_SEEDS, SEED_SETS[name])
    # spot-check membership on the boundaries too
    assert TEST_SEEDS[0] not in SEED_SETS[name]
    assert TEST_SEEDS[-1] not in SEED_SETS[name]


def test_check_disjoint_raises_assertion_error_on_overlap(monkeypatch):
    """check_disjoint must read the SEED_SETS mapping at call time.

    Interpretation: patching an entry of ``SEED_SETS`` so that it overlaps
    another one makes ``check_disjoint()`` raise AssertionError.
    """
    patched = dict(SEED_SETS)
    patched["DEV_SEEDS"] = range(100_100, 100_300)  # overlaps TUNE_SEEDS
    monkeypatch.setattr(seeds_module, "SEED_SETS", patched)
    with pytest.raises(AssertionError):
        seeds_module.check_disjoint()

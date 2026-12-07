"""Legal-action enumeration, dedup, ordering and illegal actions (rules.md §3, §4)."""

import dataclasses

import pytest

from blockmind.tetris import (
    IllegalActionError,
    Placement,
    PIECES,
    TetrisEnv,
)

E = "." * 10


def board(*bottom_rows):
    rows = [E] * (20 - len(bottom_rows)) + list(bottom_rows)
    assert len(rows) == 20 and all(len(r) == 10 for r in rows)
    return rows


def make_env(piece, next_piece="I", rows=None, seed=0):
    env = TetrisEnv()
    env.reset(seed)
    env.set_pieces(piece, next_piece)
    if rows is not None:
        env.set_board(rows)
    return env


# Number of in-bounds columns per *kept* rotation, i.e. 10 - width + 1, where the
# widths come from the normalised shapes (I r0 = 4 wide, I r1 = 1 wide, ...).
# Rotations missing from a dict are duplicates and must not appear.
KEPT_COLUMNS = {
    "I": {0: 7, 1: 10},                  # 7 + 10 = 17
    "O": {0: 9},                         # 9
    "T": {0: 8, 1: 9, 2: 8, 3: 9},       # 34
    "S": {0: 8, 1: 9},                   # 17
    "Z": {0: 8, 1: 9},                   # 17
    "J": {0: 8, 1: 9, 2: 8, 3: 9},       # 34
    "L": {0: 8, 1: 9, 2: 8, 3: 9},       # 34
}
EXPECTED_COUNTS = {"O": 9, "I": 17, "S": 17, "Z": 17, "T": 34, "J": 34, "L": 34}

BOARDS = {
    "empty": board(),
    "staircase": board("....#.....", "...##.....", "..###.....", ".####....."),
    "holes": board(".#........", "#.........", E, "#.#......."),
    "tall_column": board(*["#........."] * 18),
    "well_stack": board(*["#########."] * 10),
    # Every column occupied right up to the top visible row: every placement is
    # still "legal" (in bounds); the counts do not depend on the board.
    "full_stack": ["#########."] * 20,
}


def expected_actions(piece):
    return [
        Placement(rotation, column)
        for rotation in sorted(KEPT_COLUMNS[piece])
        for column in range(KEPT_COLUMNS[piece][rotation])
    ]


# --------------------------------------------------------------------------- counts


@pytest.mark.parametrize("piece", PIECES)
def test_legal_action_count_on_empty_board(piece):
    env = make_env(piece)
    assert len(env.get_legal_actions()) == EXPECTED_COUNTS[piece]


@pytest.mark.parametrize("piece", PIECES)
@pytest.mark.parametrize("name", sorted(BOARDS))
def test_legal_action_count_is_board_independent(piece, name):
    env = make_env(piece, rows=BOARDS[name])
    assert len(env.get_legal_actions()) == EXPECTED_COUNTS[piece]


def test_count_table_sanity():
    # Cross-check KEPT_COLUMNS against the counts quoted in the spec.
    for piece, cols in KEPT_COLUMNS.items():
        assert sum(cols.values()) == EXPECTED_COUNTS[piece]


# ------------------------------------------------------------- exact list and order


@pytest.mark.parametrize("piece", PIECES)
def test_legal_actions_exact_list_and_order(piece):
    env = make_env(piece)
    assert env.get_legal_actions() == expected_actions(piece)


@pytest.mark.parametrize("piece", PIECES)
def test_legal_actions_sorted_unique_by_rotation_then_column(piece):
    actions = make_env(piece).get_legal_actions()
    keys = [(a.rotation, a.column) for a in actions]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize(
    "piece,absent",
    [
        ("O", [1, 2, 3]),
        ("I", [2, 3]),
        ("S", [2, 3]),
        ("Z", [2, 3]),
        ("T", []),
        ("J", []),
        ("L", []),
    ],
)
def test_duplicate_rotations_removed(piece, absent):
    rotations = {a.rotation for a in make_env(piece).get_legal_actions()}
    assert rotations == set(range(4)) - set(absent)


def test_first_in_order_is_kept_for_duplicates():
    # I rotation 2 is the same cells as rotation 0, so rotation 0 survives.
    actions = make_env("I").get_legal_actions()
    assert Placement(0, 0) in actions
    assert Placement(2, 0) not in actions
    assert Placement(1, 9) in actions and Placement(3, 9) not in actions


@pytest.mark.parametrize("piece", PIECES)
def test_observation_legal_actions_match_get_legal_actions(piece):
    env = make_env(piece)
    obs = env.get_observation()
    assert isinstance(obs.legal_actions, tuple)
    assert list(obs.legal_actions) == env.get_legal_actions()


def test_legal_actions_follow_current_piece_after_step():
    env = make_env("O", "I")
    assert len(env.get_legal_actions()) == 9
    result = env.step(Placement(0, 0))
    assert result.observation.current_piece == "I"
    assert len(env.get_legal_actions()) == 17
    assert list(result.observation.legal_actions) == env.get_legal_actions()


def test_reset_legal_actions_belong_to_current_piece():
    env = TetrisEnv()
    obs = env.reset(11)
    assert len(obs.legal_actions) == EXPECTED_COUNTS[obs.current_piece]


# ----------------------------------------------------------- every legal action steps


@pytest.mark.parametrize("piece", PIECES)
def test_every_legal_action_is_accepted(piece):
    for action in make_env(piece).get_legal_actions():
        env = make_env(piece)
        result = env.step(action)  # must not raise
        assert result.observation.pieces_placed == 1


# ----------------------------------------------------------------- illegal actions

REMOVED_DUPLICATES = [
    ("O", Placement(1, 0)),   # the spec's own example
    ("O", Placement(2, 3)),
    ("O", Placement(3, 8)),
    ("I", Placement(2, 0)),
    ("I", Placement(3, 5)),
    ("S", Placement(2, 0)),
    ("S", Placement(3, 7)),
    ("Z", Placement(2, 4)),
    ("Z", Placement(3, 0)),
]

OUT_OF_BOUNDS = [
    ("I", Placement(0, 7)),    # 7 + 4 = 11 > 10
    ("I", Placement(0, -1)),
    ("I", Placement(1, 10)),   # 10 + 1 = 11 > 10
    ("I", Placement(0, 100)),
    ("O", Placement(0, 9)),    # 9 + 2 = 11
    ("O", Placement(0, -1)),
    ("T", Placement(0, 8)),    # 8 + 3 = 11
    ("T", Placement(1, 9)),    # 9 + 2 = 11
    ("T", Placement(2, 8)),
    ("T", Placement(3, 9)),
    ("S", Placement(0, 8)),
    ("S", Placement(1, 9)),
    ("Z", Placement(0, 8)),
    ("Z", Placement(1, 9)),
    ("J", Placement(0, 8)),
    ("J", Placement(3, 9)),
    ("L", Placement(2, 8)),
    ("L", Placement(1, 9)),
]

BAD_ROTATIONS = [
    ("T", Placement(4, 0)),
    ("T", Placement(-1, 0)),
    ("I", Placement(5, 3)),
]


@pytest.mark.parametrize(
    "piece,action",
    REMOVED_DUPLICATES + OUT_OF_BOUNDS + BAD_ROTATIONS,
    ids=lambda v: f"{v.rotation}-{v.column}" if isinstance(v, Placement) else v,
)
def test_illegal_action_raises_and_leaves_state_unchanged(piece, action):
    env = make_env(piece, "S", rows=BOARDS["holes"])
    twin = env.clone()  # reference for "nothing happened, RNG included"
    obs_before = env.get_observation()
    metrics_before = env.get_metrics()

    with pytest.raises(IllegalActionError):
        env.step(action)

    assert env.get_observation() == obs_before
    assert env.get_metrics() == metrics_before
    # State, including the piece stream, is untouched: the same legal step gives
    # identical results on the env that saw the illegal call and on the twin.
    assert env.step(Placement(0, 0)) == twin.step(Placement(0, 0))


@pytest.mark.parametrize("piece,action", REMOVED_DUPLICATES)
def test_removed_duplicate_never_in_legal_list(piece, action):
    assert action not in make_env(piece).get_legal_actions()


def test_repeated_illegal_actions_do_not_advance_game():
    env = make_env("O", "T")
    for _ in range(5):
        with pytest.raises(IllegalActionError):
            env.step(Placement(1, 0))
    obs = env.get_observation()
    assert (obs.current_piece, obs.next_piece, obs.pieces_placed) == ("O", "T", 0)


# --------------------------------------------------------------- Placement dataclass


def test_placement_equality_and_hash():
    assert Placement(1, 2) == Placement(1, 2)
    assert Placement(1, 2) != Placement(2, 1)
    assert len({Placement(1, 2), Placement(1, 2), Placement(0, 0)}) == 2


def test_placement_ordering_is_rotation_then_column():
    assert Placement(0, 9) < Placement(1, 0)
    assert Placement(1, 2) < Placement(1, 3)
    assert sorted([Placement(1, 0), Placement(0, 5), Placement(0, 1)]) == [
        Placement(0, 1),
        Placement(0, 5),
        Placement(1, 0),
    ]


def test_placement_is_frozen():
    p = Placement(0, 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.column = 3

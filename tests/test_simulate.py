"""M2 placement simulation (docs/evaluation_protocol.md section 2).

``simulate(board, piece, placement)`` must agree with ``TetrisEnv.step`` on
every reachable state, and raise ``IllegalActionError`` for illegal placements.
"""

import dataclasses
import random
import types

import pytest

import blockmind.tetris as tetris
from blockmind.tetris import IllegalActionError, Placement, TetrisEnv, board_features

# ``blockmind.tetris.simulate`` is a function per the spec; tolerate the
# alternative of a module that exposes a function of the same name.
simulate = tetris.simulate
if isinstance(simulate, types.ModuleType):  # pragma: no cover
    simulate = simulate.simulate
SimResult = tetris.SimResult

EMPTY = "." * 10


def rows(*tail, total=20):
    """Visible board with ``tail`` as the bottom rows, the rest empty."""
    assert len(tail) <= total
    return tuple([EMPTY] * (total - len(tail)) + list(tail))


def top_rows(*head, total=20):
    """Visible board with ``head`` as the top rows, the rest empty."""
    return tuple(list(head) + [EMPTY] * (total - len(head)))


def env_step(board, piece, placement):
    env = TetrisEnv()
    env.reset(0)
    env.set_board(list(board))
    env.set_pieces(piece, "T")
    return env.step(placement)


# --------------------------------------------------------------------------
# Matching env.step on reachable states
# --------------------------------------------------------------------------


def _rule_random(seed):
    rng = random.Random(seed)
    return lambda obs: rng.choice(obs.legal_actions)


def _rule_first(_seed):
    return lambda obs: obs.legal_actions[0]


def _rule_last(_seed):
    return lambda obs: obs.legal_actions[-1]


def _rule_greedy(_seed):
    """Prefer clears, then fewer holes, then lower stack (uses simulate)."""

    def pick(obs):
        best, best_key = None, None
        for a in obs.legal_actions:
            s = simulate(obs.board, obs.current_piece, a)
            if s.topped_out:
                key = (1, 0, 0, 0)
            else:
                f = board_features(s.board)
                key = (0, -s.lines_cleared, f["holes"], f["aggregate_height"])
            if best_key is None or key < best_key:
                best, best_key = a, key
        return best

    return pick


def _drive(seed, rule, max_steps):
    """Play with ``rule`` and compare simulate to env.step at every step."""
    env = TetrisEnv()
    obs = env.reset(seed)
    pick = rule(seed)
    total_lines = 0
    topped = False
    steps = 0
    while steps < max_steps:
        action = pick(obs)
        sim = simulate(obs.board, obs.current_piece, action)
        result = env.step(action)
        steps += 1
        assert sim.board == result.observation.board, (seed, steps)
        assert sim.lines_cleared == result.lines_cleared, (seed, steps)
        assert sim.topped_out == result.terminated, (seed, steps)
        total_lines += sim.lines_cleared
        obs = result.observation
        if result.terminated:
            topped = True
            break
    return steps, total_lines, topped


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_matches_env_step_random_play_to_top_out(seed):
    steps, _, topped = _drive(seed, _rule_random, max_steps=400)
    assert topped  # random play always tops out well within 400 pieces
    assert steps > 3


@pytest.mark.parametrize("rule", [_rule_first, _rule_last])
@pytest.mark.parametrize("seed", [10, 11, 12])
def test_matches_env_step_fixed_action_rules(rule, seed):
    _drive(seed, rule, max_steps=400)


def test_matches_env_step_greedy_play_with_line_clears():
    total = 0
    for seed in (20, 21, 22):
        _, lines, _ = _drive(seed, _rule_greedy, max_steps=60)
        total += lines
    # A greedy stacker clears lines, so the clear path is really exercised.
    assert total > 0


def test_every_legal_action_matches_a_cloned_env_step():
    env = TetrisEnv()
    obs = env.reset(7)
    rng = random.Random(7)
    checked = 0
    for _ in range(12):
        for a in obs.legal_actions:
            sim = simulate(obs.board, obs.current_piece, a)
            res = env.clone().step(a)
            assert sim.board == res.observation.board
            assert sim.lines_cleared == res.lines_cleared
            assert sim.topped_out == res.terminated
            checked += 1
        res = env.step(rng.choice(obs.legal_actions))
        obs = res.observation
        if res.terminated:
            break
    assert checked > 100


# --------------------------------------------------------------------------
# Hand-built cases
# --------------------------------------------------------------------------

ALT = tuple(["#.#.#.#.#."] * 20)  # even columns full height, odd columns empty

HAND_CASES = {
    "o_on_empty_board": dict(
        board=rows(),
        piece="O",
        placement=Placement(0, 0),
        expected=rows("##........", "##........"),
        lines=0,
        topped=False,
    ),
    "single_line_clear": dict(
        board=rows("#########."),
        piece="I",
        placement=Placement(1, 9),
        # the vertical I leaves 3 cells above the cleared row, shifted down
        expected=rows(".........#", ".........#", ".........#"),
        lines=1,
        topped=False,
    ),
    "tetris": dict(
        board=rows(*["#########."] * 4),
        piece="I",
        placement=Placement(1, 9),
        expected=rows(),
        lines=4,
        topped=False,
    ),
    "non_adjacent_double": dict(
        board=rows("#########.", "#.........", "#########."),
        piece="I",
        placement=Placement(1, 9),
        # rows 17 and 19 clear; rows 16 and 18 drop to 18 and 19
        expected=rows(".........#", "#........#"),
        lines=2,
        topped=False,
    ),
    "stuck_in_hidden_rows_without_clear_tops_out": dict(
        # block at visible row 3 under column 9; the vertical I ends up in
        # hidden row 3 and visible rows 0-2
        board=top_rows(EMPTY, EMPTY, EMPTY, ".........#"),
        piece="I",
        placement=Placement(1, 9),
        expected=top_rows(*[".........#"] * 4),
        lines=0,
        topped=True,
    ),
    "same_stack_but_one_clear_brings_it_back": dict(
        # visible row 2 is full once the I lands, so one row clears and the
        # hidden cell drops into row 0: not a top-out (clears come first)
        board=top_rows(EMPTY, EMPTY, "#########.", ".........#"),
        piece="I",
        placement=Placement(1, 9),
        expected=top_rows(*[".........#"] * 4),
        lines=1,
        topped=False,
    ),
    "clear_not_enough_still_tops_out": dict(
        # I occupies hidden rows 1-3 plus visible row 0 (full: clears);
        # the three hidden cells only drop by one, so rows 2 and 3 stay hidden
        board=top_rows("#########.", ".........#"),
        piece="I",
        placement=Placement(1, 9),
        expected=top_rows(".........#", ".........#"),
        lines=1,
        topped=True,
    ),
    "o_on_full_height_columns_tops_out": dict(
        board=ALT,
        piece="O",
        placement=Placement(0, 0),
        expected=ALT,  # the piece lands entirely in the hidden rows
        lines=0,
        topped=True,
    ),
}


@pytest.mark.parametrize("name", sorted(HAND_CASES))
def test_hand_built_cases(name):
    case = HAND_CASES[name]
    res = simulate(case["board"], case["piece"], case["placement"])
    assert isinstance(res, SimResult)
    assert res.board == case["expected"]
    assert res.lines_cleared == case["lines"]
    assert res.topped_out is case["topped"]


@pytest.mark.parametrize("name", sorted(HAND_CASES))
def test_hand_built_cases_agree_with_env_step(name):
    case = HAND_CASES[name]
    sim = simulate(case["board"], case["piece"], case["placement"])
    res = env_step(case["board"], case["piece"], case["placement"])
    assert sim.board == res.observation.board
    assert sim.lines_cleared == res.lines_cleared
    assert sim.topped_out == res.terminated


def test_result_shape_and_types():
    res = simulate(rows(), "T", Placement(0, 3))
    assert isinstance(res.board, tuple)
    assert len(res.board) == 20
    assert all(isinstance(r, str) and len(r) == 10 and set(r) <= {".", "#"} for r in res.board)
    assert isinstance(res.lines_cleared, int)
    assert isinstance(res.topped_out, bool)


def test_simresult_is_a_frozen_dataclass():
    assert dataclasses.is_dataclass(SimResult)
    res = simulate(rows(), "O", Placement(0, 0))
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.lines_cleared = 99


def test_cells_are_conserved_without_clear():
    board = rows("#...#...#.", "##.##.##.#")
    before = sum(r.count("#") for r in board)
    res = simulate(board, "L", Placement(2, 4))
    assert res.lines_cleared == 0
    assert sum(r.count("#") for r in res.board) == before + 4


# --------------------------------------------------------------------------
# Illegal placements and purity
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "piece, placement",
    [
        ("O", Placement(1, 0)),  # duplicate of (0, 0), removed from the list
        ("O", Placement(0, 9)),  # 2 wide at column 9 leaves the board
        ("I", Placement(0, 7)),  # 4 wide at column 7 leaves the board
        ("I", Placement(1, 10)),
        ("I", Placement(2, 0)),  # same cells as rotation 0
        ("S", Placement(2, 0)),  # same cells as rotation 0
        ("T", Placement(4, 0)),  # rotation out of range
        ("T", Placement(0, -1)),
        ("T", Placement(1, 9)),  # 2 wide at column 9
    ],
)
def test_illegal_placements_raise(piece, placement):
    with pytest.raises(IllegalActionError):
        simulate(rows(), piece, placement)


def test_illegal_placement_on_a_nonempty_board_also_raises():
    with pytest.raises(IllegalActionError):
        simulate(rows("#########."), "O", Placement(3, 0))


def test_every_non_listed_placement_is_illegal():
    env = TetrisEnv()
    env.reset(0)
    for piece in "IOTSZJL":
        env.set_pieces(piece, "I")
        legal = set(env.get_legal_actions())
        for rot in range(4):
            for col in range(10):
                p = Placement(rot, col)
                if p in legal:
                    simulate(rows(), piece, p)
                else:
                    with pytest.raises(IllegalActionError):
                        simulate(rows(), piece, p)


def test_input_board_is_not_mutated_and_result_is_repeatable():
    board = rows("#########.", "#.........", "#########.")
    snapshot = tuple(board)
    first = simulate(board, "I", Placement(1, 9))
    second = simulate(board, "I", Placement(1, 9))
    assert board == snapshot
    assert first == second
    assert first.board is not board


def test_env_state_is_untouched_by_simulate():
    env = TetrisEnv()
    obs = env.reset(3)
    for a in obs.legal_actions:
        simulate(obs.board, obs.current_piece, a)
    assert env.get_observation() == obs

"""M2 baseline agents (docs/evaluation_protocol.md section 2)."""

import dataclasses
import math
import random
import types

import pytest

import blockmind.tetris as tetris
from blockmind.agents import (
    DEFAULT_WEIGHTS,
    HeuristicAgent,
    HeuristicWeights,
    RandomAgent,
)
from blockmind.tetris import Placement, TetrisEnv, board_features

simulate = tetris.simulate
if isinstance(simulate, types.ModuleType):  # pragma: no cover
    simulate = simulate.simulate

EMPTY = "." * 10
ALT = tuple(["#.#.#.#.#."] * 20)  # even columns full height, odd columns empty


def rows(*tail):
    return tuple([EMPTY] * (20 - len(tail)) + list(tail))


def make_obs(board, current, nxt="I"):
    env = TetrisEnv()
    env.reset(0)
    env.set_board(list(board))
    env.set_pieces(current, nxt)
    obs = env.get_observation()
    assert obs.current_piece == current and obs.next_piece == nxt
    assert tuple(obs.board) == tuple(board)
    return obs


_LEGAL_CACHE = {}


def legal_for(piece):
    """Legal placements of ``piece`` (independent of the board, rules 4)."""
    if piece not in _LEGAL_CACHE:
        env = TetrisEnv()
        env.reset(0)
        env.set_pieces(piece, "I")
        _LEGAL_CACHE[piece] = tuple(env.get_legal_actions())
    return _LEGAL_CACHE[piece]


# --------------------------------------------------------------------------
# Reference implementation of the section 2 definitions (kept deliberately
# literal so it can be audited against the spec).
# --------------------------------------------------------------------------


def ref_features_value(w, board, lines):
    f = board_features(board)
    return (
        w.lines * lines
        - w.holes * f["holes"]
        - w.aggregate_height * f["aggregate_height"]
        - w.bumpiness * f["bumpiness"]
    )


def ref_value(w, sim):
    if sim.topped_out:
        return -math.inf
    return ref_features_value(w, sim.board, sim.lines_cleared)


def ref_argmax(values, actions):
    best, best_v = None, -math.inf
    for a, v in zip(actions, values):
        if best is None or v > best_v:
            best, best_v = a, v
    if best_v == -math.inf:
        return actions[0]
    return best


def ref_greedy(obs, w=DEFAULT_WEIGHTS):
    vals = [ref_value(w, simulate(obs.board, obs.current_piece, a)) for a in obs.legal_actions]
    return ref_argmax(vals, list(obs.legal_actions))


def ref_lookahead_values(obs, w=DEFAULT_WEIGHTS):
    vals = []
    for a in obs.legal_actions:
        s1 = simulate(obs.board, obs.current_piece, a)
        if s1.topped_out:
            vals.append(-math.inf)
            continue
        best = -math.inf
        for b in legal_for(obs.next_piece):
            s2 = simulate(s1.board, obs.next_piece, b)
            if s2.topped_out:
                continue
            best = max(best, ref_features_value(w, s2.board, s1.lines_cleared + s2.lines_cleared))
        vals.append(best)
    return vals


def ref_lookahead(obs, w=DEFAULT_WEIGHTS):
    return ref_argmax(ref_lookahead_values(obs, w), list(obs.legal_actions))


def play(agent, seed, n_pieces):
    """Run ``agent`` in a TetrisEnv, asserting legality; return chosen actions."""
    env = TetrisEnv(max_pieces=n_pieces)
    obs = env.reset(seed)
    agent.reset(seed)
    actions = []
    while obs.legal_actions:
        a = agent.act(obs)
        assert a in obs.legal_actions
        actions.append(a)
        res = env.step(a)
        obs = res.observation
        if res.terminated or res.truncated:
            break
    return actions


def static_observations(seed=0, n=10):
    """A fixed list of observations (from first-legal play) for agent comparisons."""
    env = TetrisEnv()
    obs = env.reset(seed)
    out = []
    for _ in range(n):
        out.append(obs)
        obs = env.step(obs.legal_actions[0]).observation
    return out


# --------------------------------------------------------------------------
# RandomAgent
# --------------------------------------------------------------------------


def test_random_agent_has_a_name():
    assert isinstance(RandomAgent().name, str) and RandomAgent().name


@pytest.mark.parametrize("seed", [0, 1, 123456])
def test_random_agent_returns_legal_actions_for_whole_game(seed):
    actions = play(RandomAgent(), seed, 40)
    assert len(actions) >= 1


def test_random_agent_is_reproducible_per_seed():
    assert play(RandomAgent(), 5, 25) == play(RandomAgent(), 5, 25)


def test_random_agent_reset_restarts_the_stream():
    agent = RandomAgent()
    first = play(agent, 9, 15)
    second = play(agent, 9, 15)  # play() calls reset(9) again
    assert first == second


def test_random_agent_matches_the_specified_rng_stream():
    """reset(seed) -> random.Random(seed + seed_offset); act -> rng.choice(legal)."""
    for offset in (0, 3):
        seed = 11
        agent = RandomAgent(seed_offset=offset)
        got = play(agent, seed, 20)

        rng = random.Random(seed + offset)
        env = TetrisEnv(max_pieces=20)
        obs = env.reset(seed)
        expected = []
        while obs.legal_actions:
            a = rng.choice(obs.legal_actions)
            expected.append(a)
            res = env.step(a)
            obs = res.observation
            if res.terminated or res.truncated:
                break
        assert got == expected


def _choices(agent, seed, observations):
    agent.reset(seed)
    return [agent.act(o) for o in observations]


def test_random_agent_differs_across_seeds():
    observations = static_observations()
    a = _choices(RandomAgent(), 1, observations)
    b = _choices(RandomAgent(), 2, observations)
    assert a != b
    for o, x in zip(observations, a):
        assert x in o.legal_actions


def test_random_agent_seed_offset_shifts_the_seed():
    observations = static_observations()
    shifted = _choices(RandomAgent(seed_offset=5), 1, observations)
    same = _choices(RandomAgent(seed_offset=0), 6, observations)
    other = _choices(RandomAgent(seed_offset=0), 1, observations)
    assert shifted == same  # seed + offset is all that matters
    assert shifted != other  # and the offset really changes the stream


# --------------------------------------------------------------------------
# HeuristicWeights / DEFAULT_WEIGHTS
# --------------------------------------------------------------------------


def test_default_weights_values():
    assert DEFAULT_WEIGHTS.lines == pytest.approx(0.760666)
    assert DEFAULT_WEIGHTS.holes == pytest.approx(0.35663)
    assert DEFAULT_WEIGHTS.aggregate_height == pytest.approx(0.510066)
    assert DEFAULT_WEIGHTS.bumpiness == pytest.approx(0.184483)


def test_weights_are_a_frozen_dataclass_with_keyword_fields():
    assert dataclasses.is_dataclass(HeuristicWeights)
    w = HeuristicWeights(lines=1.0, holes=2.0, aggregate_height=3.0, bumpiness=4.0)
    assert (w.lines, w.holes, w.aggregate_height, w.bumpiness) == (1.0, 2.0, 3.0, 4.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        w.lines = 5.0
    assert HeuristicWeights(1.0, 2.0, 3.0, 4.0) == w  # positional order of the spec


def test_reference_value_formula_against_hand_computation():
    """Hand-computed section 2 value: row 19 = '#####.....', O at (0, 0).

    Heights [3,3,1,1,1,0,0,0,0,0]: aggregate 9, bumpiness 3, no holes, no lines.
    value = -0.510066*9 - 0.184483*3 = -5.144043
    """
    sim = simulate(rows("#####....."), "O", Placement(0, 0))
    assert ref_value(DEFAULT_WEIGHTS, sim) == pytest.approx(-5.144043, abs=1e-6)


# --------------------------------------------------------------------------
# HeuristicAgent, 1-ply
# --------------------------------------------------------------------------


def test_heuristic_agent_has_a_name():
    assert isinstance(HeuristicAgent().name, str) and HeuristicAgent().name


def test_heuristic_defaults():
    # constructible without arguments and with the spec's keyword names
    HeuristicAgent()
    HeuristicAgent(weights=DEFAULT_WEIGHTS, lookahead=False)


@pytest.mark.parametrize("seed", [0, 1])
def test_heuristic_always_legal_and_deterministic(seed):
    first = play(HeuristicAgent(), seed, 40)
    second = play(HeuristicAgent(), seed, 40)
    assert first == second
    assert len(first) == 40  # a sane 1-ply agent never tops out in 40 pieces


def test_heuristic_decision_does_not_depend_on_reset_seed():
    obs = make_obs(rows("#####....."), "O")
    agent = HeuristicAgent()
    agent.reset(1)
    a = agent.act(obs)
    agent.reset(987654)
    b = agent.act(obs)
    assert a == b


def test_heuristic_matches_reference_argmax_on_reachable_states():
    env = TetrisEnv()
    obs = env.reset(31)
    rng = random.Random(31)
    agent = HeuristicAgent()
    agent.reset(31)
    for _ in range(14):
        assert agent.act(obs) == ref_greedy(obs)
        obs = env.step(rng.choice(obs.legal_actions)).observation  # varied states


def test_heuristic_vertical_i_fills_a_well_for_a_tetris():
    # four rows complete except column 9: only a vertical I at column 9 clears
    # them (value 0.760666*4 = 3.042664 on an empty result board)
    board = rows(*["#########."] * 4)
    obs = make_obs(board, "I", "O")
    best = HeuristicAgent().act(obs)
    assert best == Placement(1, 9)
    sim = simulate(board, "I", best)
    assert sim.lines_cleared == 4
    assert ref_value(DEFAULT_WEIGHTS, sim) == pytest.approx(0.760666 * 4)


def test_heuristic_prefers_the_well_with_a_clear_over_a_hole():
    # Row 19 = '###.######': a vertical I in column 3 clears it (value -1.87643,
    # heights [0,0,0,3,0,...]).  Horizontal I placements either bridge the gap
    # (a hole) or pile up (value -7.36879 for I at columns 4-7); every other
    # vertical placement is worse than -1.87643.
    board = rows("###.######")
    obs = make_obs(board, "I", "O")
    best = HeuristicAgent().act(obs)
    assert best == Placement(1, 3)
    sim = simulate(board, "I", best)
    assert sim.lines_cleared == 1
    assert ref_value(DEFAULT_WEIGHTS, sim) == pytest.approx(-1.87643, abs=1e-5)


def test_heuristic_avoids_creating_a_hole_and_ties_go_to_first_legal_action():
    # Row 19 = '#####.....'; O placements.  Hand values:
    #   (0,0) (0,5) (0,8): no hole, aggregate 9, bumpiness 3 -> -5.144043 (best, tied)
    #   (0,1) (0,2) (0,3) (0,6) (0,7): aggregate 9, bumpiness 5 -> -5.513009
    #   (0,4): rests on column 4 and leaves a hole in column 5 -> -6.379705
    # The tie among the three best goes to the first in legal order: (0, 0).
    board = rows("#####.....")
    obs = make_obs(board, "O")
    legal = list(obs.legal_actions)
    best = HeuristicAgent().act(obs)
    assert best == Placement(0, 0)
    assert legal.index(Placement(0, 0)) < legal.index(Placement(0, 5)) < legal.index(Placement(0, 8))
    chosen = simulate(board, "O", best)
    assert board_features(chosen.board)["holes"] == 0
    # the hole-creating placement really exists and scores lower
    holey = simulate(board, "O", Placement(0, 4))
    assert board_features(holey.board)["holes"] == 1
    assert ref_value(DEFAULT_WEIGHTS, holey) < ref_value(DEFAULT_WEIGHTS, chosen)


def test_heuristic_custom_weights_are_used():
    # With only a 'holes' penalty, every hole-free placement ties at 0 and the
    # first legal hole-free action wins (rotation 0, column 0 on an empty board).
    w = HeuristicWeights(lines=0.0, holes=1.0, aggregate_height=0.0, bumpiness=0.0)
    obs = make_obs(rows(), "T")
    assert HeuristicAgent(weights=w).act(obs) == obs.legal_actions[0]
    # With a reward for stacking high (negative height weight) the agent
    # chooses a different, taller placement than the default agent does.
    tall = HeuristicWeights(lines=0.0, holes=0.0, aggregate_height=-1.0, bumpiness=0.0)
    board = rows("#####.....")
    obs2 = make_obs(board, "O")
    chosen = HeuristicAgent(weights=tall).act(obs2)
    assert chosen == ref_greedy(obs2, tall)
    assert chosen != HeuristicAgent().act(obs2)


def test_heuristic_topout_is_minus_infinity_when_a_safe_move_exists():
    # Columns 0,2,4,6,8 are full height; odd columns are empty wells.  Every
    # placement tops out except a vertical I dropped into a well.  A top-out
    # leaves the visible board unchanged, which a plain value formula would
    # score *higher* than the safe placements, so only the -inf rule avoids it.
    obs = make_obs(ALT, "I", "O")
    assert simulate(ALT, "I", Placement(0, 0)).topped_out
    assert Placement(0, 0) == obs.legal_actions[0]
    safe = [a for a in obs.legal_actions if not simulate(ALT, "I", a).topped_out]
    assert safe == [Placement(1, c) for c in (1, 3, 5, 7, 9)]
    # wells 1, 3, 5, 7 tie (bumpiness 172); well 9 is worse (176); first wins
    assert HeuristicAgent().act(obs) == Placement(1, 1)


def test_heuristic_ties_go_to_first_safe_action_with_zero_weights():
    zero = HeuristicWeights(lines=0.0, holes=0.0, aggregate_height=0.0, bumpiness=0.0)
    # empty board: all values are 0, so the very first legal action wins
    obs = make_obs(rows(), "S")
    assert HeuristicAgent(weights=zero).act(obs) == obs.legal_actions[0]
    # alternating board: top-out moves are -inf, so the first *safe* one wins
    obs2 = make_obs(ALT, "I", "O")
    assert HeuristicAgent(weights=zero).act(obs2) == Placement(1, 1)


def test_heuristic_all_topout_falls_back_to_first_legal_action():
    # O on the alternating board: every placement spans a full-height column
    obs = make_obs(ALT, "O", "I")
    assert all(simulate(ALT, "O", a).topped_out for a in obs.legal_actions)
    assert HeuristicAgent().act(obs) == obs.legal_actions[0]


# --------------------------------------------------------------------------
# HeuristicAgent, lookahead
# --------------------------------------------------------------------------


def test_lookahead_is_a_pure_function_of_the_observation():
    obs = make_obs(rows("##......##"), "O", "I")
    agent = HeuristicAgent(lookahead=True)
    agent.reset(0)
    first = agent.act(obs)
    assert first in obs.legal_actions
    assert agent.act(obs) == first  # same agent, same obs
    clone = dataclasses.replace(obs)  # equal but distinct Observation object
    assert agent.act(clone) == first
    fresh = HeuristicAgent(lookahead=True)
    fresh.reset(424242)  # the seed must not matter
    assert fresh.act(obs) == first


def test_lookahead_uses_the_visible_next_piece():
    board = rows("##......##")
    # Same board and current piece, different next piece: the decision must
    # follow the 2-ply reference for each next piece.
    for nxt in ("I", "O"):
        obs = make_obs(board, "O", nxt)
        assert HeuristicAgent(lookahead=True).act(obs) == ref_lookahead(obs)
    assert HeuristicAgent(lookahead=True).act(make_obs(board, "O", "I")) == Placement(0, 2)


def test_lookahead_prefers_a_move_that_enables_a_next_piece_clear():
    # Row 19 = '##......##': six empty cells in columns 2-7.  Current O, next I.
    #  - 1-ply values tie for O at columns 0, 2, 6, 8 (-4.8185, no clear
    #    possible yet), so the 1-ply agent takes the first: (0, 0).
    #  - 2-ply: O at (0, 2) or (0, 6) leaves a 4-wide gap that the I fills,
    #    clearing the row: best total -0.6284, against -6.8587 for (0, 0).
    #    The tie between (0, 2) and (0, 6) goes to the first: (0, 2).
    board = rows("##......##")
    obs = make_obs(board, "O", "I")

    one_ply = HeuristicAgent(lookahead=False).act(obs)
    two_ply = HeuristicAgent(lookahead=True).act(obs)
    assert one_ply == Placement(0, 0)
    assert two_ply == Placement(0, 2)

    # the reference agrees and the 2-ply gain is strict
    vals = ref_lookahead_values(obs)
    actions = list(obs.legal_actions)
    v = dict(zip(actions, vals))
    assert v[Placement(0, 2)] > v[Placement(0, 0)]
    assert v[Placement(0, 2)] == pytest.approx(-0.6284, abs=1e-4)
    assert v[Placement(0, 0)] == pytest.approx(-6.8587, abs=1e-4)
    assert ref_lookahead(obs) == Placement(0, 2)

    # and the enabling move really does allow a clear by the next piece
    s1 = simulate(board, "O", two_ply)
    clears = [simulate(s1.board, "I", b).lines_cleared for b in legal_for("I")]
    assert max(clears) == 1
    s1_bad = simulate(board, "O", one_ply)
    assert max(simulate(s1_bad.board, "I", b).lines_cleared for b in legal_for("I")) == 0


def test_lookahead_all_followups_topping_out_is_minus_infinity():
    # Current I, next O on the alternating board.  Placements that top out
    # themselves are -inf, and the five safe well placements are -inf too
    # because every O placement afterwards tops out.  Everything is -inf, so
    # the agent returns legal_actions[0] -- while the 1-ply agent finds the
    # safe well (1, 1).
    obs = make_obs(ALT, "I", "O")
    assert HeuristicAgent(lookahead=False).act(obs) == Placement(1, 1)
    assert HeuristicAgent(lookahead=True).act(obs) == obs.legal_actions[0]
    assert all(v == -math.inf for v in ref_lookahead_values(obs))


def test_lookahead_matches_reference_on_reachable_states():
    env = TetrisEnv()
    obs = env.reset(77)
    rng = random.Random(77)
    agent = HeuristicAgent(lookahead=True)
    agent.reset(77)
    for _ in range(3):
        act = agent.act(obs)
        assert act in obs.legal_actions
        assert act == ref_lookahead(obs)
        obs = env.step(rng.choice(obs.legal_actions)).observation


def test_lookahead_plays_legal_and_deterministic_games():
    first = play(HeuristicAgent(lookahead=True), 3, 6)
    second = play(HeuristicAgent(lookahead=True), 3, 6)
    assert first == second
    assert len(first) == 6

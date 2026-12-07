"""Seeded determinism, 7-bag generator and clone() (docs/rules.md §7, §11)."""

import random

import pytest

from blockmind.tetris import PIECES, Placement, TetrisEnv

E = "." * 10
EMPTY = [E] * 20
SEEDS = [0, 1, 2, 42, 12345]


def trajectory(seed, steps, max_pieces=None, env=None):
    """Drive an env with a fixed rule and record everything observable.

    The action rule is legal[(i * 7) % len(legal)]. A deterministic set_board(EMPTY)
    every 4th step keeps the stack from topping out so a few hundred steps run;
    set_board is part of the (identical) action sequence for every run.
    """
    if env is None:
        env = TetrisEnv(max_pieces=max_pieces)
        env.reset(seed)
    log = [env.get_observation()]
    for i in range(steps):
        if i % 4 == 3:
            env.set_board(EMPTY)
        legal = env.get_legal_actions()
        result = env.step(legal[(i * 7) % len(legal)])
        log.append((result, env.get_metrics()))
        if result.terminated or result.truncated:
            break
    return log


def piece_sequence(env, n):
    """The first n pieces of the stream: current, next, then each new next piece."""
    obs = env.get_observation()
    seq = [obs.current_piece, obs.next_piece]
    while len(seq) < n:
        env.set_board(EMPTY)  # never top out
        seq.append(env.step(Placement(0, 0)).observation.next_piece)
    return seq[:n]


def fresh_sequence(seed, n):
    env = TetrisEnv()
    env.reset(seed)
    return piece_sequence(env, n)


def reference_bags(seed, bags):
    rng = random.Random(seed)
    out = []
    for _ in range(bags):
        bag = list("IOTSZJL")
        rng.shuffle(bag)
        out += bag
    return out


# ------------------------------------------------------------- same seed, same game


@pytest.mark.parametrize("seed", SEEDS)
def test_same_seed_same_actions_identical_trajectory(seed):
    a = trajectory(seed, 300)
    b = trajectory(seed, 300)
    assert len(a) == 301  # the rule never tops out, so all 300 steps ran
    assert a == b


def test_trajectory_uses_varied_boards():
    # Guard against a vacuous comparison.
    log = trajectory(0, 60)
    boards = {entry[0].observation.board for entry in log[1:]}
    assert len(boards) > 10


def test_same_seed_with_max_pieces_identical_and_truncates():
    a = trajectory(7, 300, max_pieces=50)
    b = trajectory(7, 300, max_pieces=50)
    assert a == b
    assert a[-1][0].truncated is True
    assert len(a) == 51  # initial observation + 50 steps


def test_reset_same_seed_returns_same_initial_observation():
    env = TetrisEnv()
    first = env.reset(9)
    trajectory(9, 20, env=env)
    assert env.reset(9) == first


def test_reset_restarts_the_piece_stream():
    env = TetrisEnv()
    env.reset(5)
    first = piece_sequence(env, 30)
    env.reset(5)
    assert piece_sequence(env, 30) == first


def test_different_seeds_give_different_piece_sequences():
    seqs = {tuple(fresh_sequence(seed, 28)) for seed in range(10)}
    assert len(seqs) == 10


# ----------------------------------------------------------------------- 7-bag


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7, 2024])
def test_every_aligned_block_of_seven_is_a_permutation(seed):
    seq = fresh_sequence(seed, 707)
    assert len(seq) == 707
    for start in range(0, 707 - 6, 7):
        assert sorted(seq[start:start + 7]) == sorted(PIECES), (seed, start)


@pytest.mark.parametrize("seed", [0, 1, 2, 42, 999])
def test_stream_never_repeats_a_piece_within_a_bag(seed):
    seq = fresh_sequence(seed, 70)
    assert set(seq) <= set(PIECES)
    for start in range(0, 70, 7):
        assert len(set(seq[start:start + 7])) == 7


@pytest.mark.parametrize("seed", SEEDS)
def test_first_bag_matches_random_shuffle_of_iotszjl(seed):
    # Spec §7: list "I O T S Z J L" shuffled with random.Random(seed).shuffle.
    assert fresh_sequence(seed, 7) == reference_bags(seed, 1)


@pytest.mark.parametrize("seed", SEEDS)
def test_later_bags_match_reference_generator(seed):
    # Interpretation: every refill starts again from the order I O T S Z J L and is
    # shuffled by the same RNG. (The spec does not say this outright.)
    assert fresh_sequence(seed, 35) == reference_bags(seed, 5)


def test_current_becomes_previous_next():
    env = TetrisEnv()
    obs = env.reset(4)
    for _ in range(30):
        env.set_board(EMPTY)
        nxt = obs.next_piece
        obs = env.step(Placement(0, 0)).observation
        assert obs.current_piece == nxt


@pytest.mark.parametrize("seed", [0, 3])
def test_set_pieces_leaves_generator_untouched(seed):
    # Overriding current/next must not consume or reseed the RNG: after one step
    # the new next piece is the third piece of the normal stream.
    expected = fresh_sequence(seed, 20)
    env = TetrisEnv()
    env.reset(seed)
    env.set_pieces("T", "S")
    result = env.step(Placement(0, 0))
    assert result.observation.current_piece == "S"
    stream = [result.observation.next_piece]
    while len(stream) < 18:
        env.set_board(EMPTY)
        stream.append(env.step(Placement(0, 0)).observation.next_piece)
    assert stream == expected[2:20]


# ----------------------------------------------------------------------- clone()


def test_clone_is_a_separate_env_with_same_state():
    env = TetrisEnv()
    env.reset(6)
    env.step(Placement(0, 0))
    twin = env.clone()
    assert twin is not env
    assert isinstance(twin, TetrisEnv)
    assert twin.get_observation() == env.get_observation()
    assert twin.get_metrics() == env.get_metrics()


def test_clone_identical_future():
    env = TetrisEnv()
    env.reset(8)
    trajectory(8, 5, env=env)  # mid-bag, mid-game
    twin = env.clone()
    assert trajectory(None, 300, env=env) == trajectory(None, 300, env=twin)


def test_stepping_clone_does_not_change_original():
    env = TetrisEnv()
    env.reset(10)
    env.step(Placement(0, 0))
    obs, metrics = env.get_observation(), env.get_metrics()
    twin = env.clone()
    trajectory(None, 40, env=twin)
    twin.set_board(["#" * 10] * 20)
    twin.set_pieces("Z", "Z")
    assert env.get_observation() == obs
    assert env.get_metrics() == metrics


def test_stepping_original_does_not_change_clone():
    env = TetrisEnv()
    env.reset(10)
    twin = env.clone()
    obs, metrics = twin.get_observation(), twin.get_metrics()
    trajectory(None, 40, env=env)
    assert twin.get_observation() == obs
    assert twin.get_metrics() == metrics


def test_clone_rng_state_is_independent():
    # If the RNG object were shared, advancing the clone through several bag
    # refills would change what the original draws afterwards.
    env = TetrisEnv()
    env.reset(12)
    twin = env.clone()
    twin_stream = piece_sequence(twin, 100)
    env_stream = piece_sequence(env, 100)
    assert env_stream == twin_stream == fresh_sequence(12, 100)


def test_clone_keeps_max_pieces_and_progress():
    env = TetrisEnv(max_pieces=3)
    env.reset(0)
    env.step(Placement(0, 0))
    env.set_board(EMPTY)
    env.step(Placement(0, 0))
    twin = env.clone()
    assert twin.step(Placement(0, 0)).truncated is True
    assert env.step(Placement(0, 0)).truncated is True


def test_clone_of_finished_env_stays_finished():
    from blockmind.tetris import GameOverError

    env = TetrisEnv(max_pieces=1)
    env.reset(0)
    env.step(Placement(0, 0))
    twin = env.clone()
    with pytest.raises(GameOverError):
        twin.step(Placement(0, 0))
    assert twin.get_legal_actions() == []

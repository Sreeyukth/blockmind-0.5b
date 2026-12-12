"""Fixed-horizon rollout rewards for GRPO (docs/grpo_spec.md).

Each GRPO "prompt" is a game state snapshot (a cloned ``TetrisEnv``).  A candidate action is scored
by applying it to a clone of that snapshot and letting a fixed continuation policy play the next
``horizon`` pieces.  Clones share the RNG state, so every candidate for a state sees the identical
future piece sequence (plan section 6, "GRPO safeguards").

The reward (``RewardConfig``) is the line clears over the rollout plus the heuristic value of the
board left at the end, minus a penalty if the game tops out inside the horizon.  All components
are returned separately so they can be logged and re-weighted in ablations without re-running
rollouts.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

from blockmind.agents import HeuristicAgent, HeuristicWeights
from blockmind.tetris import Placement, TetrisEnv


@dataclass(frozen=True)
class RewardConfig:
    """reward = clears + terminal_coef * terminal_value - top_out_penalty * topped_out

    clears:   ``line_term="lines"``: w_lines * lines cleared in the rollout;
              ``line_term="score"``: w_lines * score / 100 (1, 3, 5, 8 per 1-4 lines: rewards multi-line clears).
    terminal: -(w_holes * holes + w_agg * aggregate_height + w_bump * bumpiness) of the board left at the
              end of the rollout.  Weights are the tuned heuristic weights (D-008), not new constants.
    Without the terminal term the reward is exploitable (D-021): maximising rollout score alone
    leaves holes beyond the horizon and tops out.
    """

    horizon: int = 20  # pieces played by the continuation policy after the candidate action
    continuation: str = "2ply"  # "1ply" | "2ply" tuned heuristic
    line_term: str = "lines"  # "lines" | "score"
    terminal_coef: float = 1.0
    top_out_penalty: float = 20.0  # subtracted if the game ends inside the rollout
    invalid_penalty: float = 20.0  # unparseable or illegal reply (no rollout)


@dataclass(frozen=True)
class GRPOState:
    """A state snapshot: the env is positioned just before the decision."""

    seed: int
    step: int
    env: TetrisEnv


def continuation_agent(kind: str, weights: dict) -> HeuristicAgent:
    if kind not in ("1ply", "2ply"):
        raise ValueError(f"unknown continuation {kind!r}")
    return HeuristicAgent(HeuristicWeights(**weights), lookahead=kind == "2ply")


def rollout_components(env: TetrisEnv, action: Placement, horizon: int, agent: HeuristicAgent) -> dict:
    """Apply ``action`` to a clone of ``env``, then play ``horizon`` pieces with ``agent``.

    Returns the raw components (the caller's env is not modified):
    score, lines (over the candidate move plus the rollout), immediate_lines, topped_out,
    pieces (placed in this rollout, including the candidate move), and the final board's holes,
    aggregate_height, bumpiness and max_height.
    """
    e = env.clone()
    score0, lines0 = e._score, e._lines  # noqa: SLF001 - read-only access to counters
    res = e.step(action)
    immediate = res.lines_cleared
    pieces = 1
    while not e.done and pieces <= horizon:
        obs = e.get_observation()
        e.step(agent.act(obs))
        pieces += 1
    m = e.get_metrics()
    return {
        "score": m["score"] - score0,
        "lines": m["lines_cleared"] - lines0,
        "immediate_lines": immediate,
        "topped_out": bool(m["game_over"]),
        "pieces": pieces,
        "holes": m["holes"],
        "aggregate_height": m["aggregate_height"],
        "bumpiness": m["bumpiness"],
        "max_height": m["max_height"],
    }


def reward_from_components(c: dict | None, cfg: RewardConfig, weights: dict) -> float:
    """Scalar reward from rollout components and the tuned heuristic ``weights``.
    ``None`` components mean an invalid reply."""
    if c is None:
        return -cfg.invalid_penalty
    if cfg.line_term == "lines":
        clears = weights["lines"] * c["lines"]
    elif cfg.line_term == "score":
        clears = weights["lines"] * c["score"] / 100.0
    else:
        raise ValueError(f"unknown line_term {cfg.line_term!r}")
    terminal = -(weights["holes"] * c["holes"] + weights["aggregate_height"] * c["aggregate_height"]
                 + weights["bumpiness"] * c["bumpiness"])
    return clears + cfg.terminal_coef * terminal - (cfg.top_out_penalty if c["topped_out"] else 0.0)


def make_state_pool(
    seeds: list[int],
    weights: dict,
    max_pieces: int = 300,
    every: int = 7,
    epsilon: float = 0.05,
    behaviour: str = "2ply",
) -> list[GRPOState]:
    """Snapshots every ``every`` pieces from games played by the tuned heuristic with epsilon-random
    moves (the data-v1 behaviour policy, D-011).  Deterministic for given arguments."""
    agent = continuation_agent(behaviour, weights)
    out: list[GRPOState] = []
    for seed in seeds:
        rng = random.Random(seed * 7919 + 23)
        env = TetrisEnv()
        obs = env.reset(seed)
        while not env.done and obs.pieces_placed < max_pieces:
            if obs.pieces_placed % every == every - 1:
                out.append(GRPOState(seed, obs.pieces_placed, env.clone()))
            a = rng.choice(obs.legal_actions) if rng.random() < epsilon else agent.act(obs)
            obs = env.step(a).observation
    return out


def config_dict(cfg: RewardConfig) -> dict:
    return asdict(cfg)

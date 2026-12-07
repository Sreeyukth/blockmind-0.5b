"""Evaluation runner (docs/evaluation_protocol.md §3)."""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path

from blockmind.agents.base import Agent
from blockmind.tetris import RULES_VERSION, TetrisEnv

EVAL_VERSION = "eval-v1"


@dataclass
class GameRecord:
    seed: int
    pieces_placed: int
    lines_cleared: int
    score: int
    game_over: bool
    invalid_action: bool
    final_holes: int
    final_aggregate_height: int
    final_bumpiness: int
    final_max_height: int
    actions: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class EvalReport:
    games: list[GameRecord]
    summary: dict

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "rules_version": RULES_VERSION,
            "eval_version": EVAL_VERSION,
            "summary": self.summary,
            "games": [asdict(g) for g in self.games],
        }
        path.write_text(json.dumps(payload, indent=1))


def play_game(make_agent: Callable[[], Agent], max_pieces: int, seed: int) -> GameRecord:
    agent = make_agent()
    env = TetrisEnv(max_pieces=max_pieces)
    agent.reset(seed)
    obs = env.reset(seed)
    actions: list[tuple[int, int]] = []
    invalid = False
    while True:
        try:
            action = agent.act(obs)
        except Exception:
            invalid = True
            break
        if action not in obs.legal_actions:
            invalid = True
            break
        actions.append((action.rotation, action.column))
        result = env.step(action)
        obs = result.observation
        if result.terminated or result.truncated:
            break
    m = env.get_metrics()
    return GameRecord(
        seed=seed,
        pieces_placed=m["pieces_placed"],
        lines_cleared=m["lines_cleared"],
        score=m["score"],
        game_over=m["game_over"] or invalid,
        invalid_action=invalid,
        final_holes=m["holes"],
        final_aggregate_height=m["aggregate_height"],
        final_bumpiness=m["bumpiness"],
        final_max_height=m["max_height"],
        actions=actions,
    )


def _stats(values: list[float]) -> dict:
    n = len(values)
    std = statistics.pstdev(values) if n else 0.0
    return {
        "mean": statistics.fmean(values) if n else 0.0,
        "std": std,
        "ci95": 1.96 * std / math.sqrt(n) if n else 0.0,
        "min": min(values) if n else 0,
        "median": statistics.median(values) if n else 0,
        "max": max(values) if n else 0,
    }


def summarise(games: list[GameRecord], max_pieces: int, agent_name: str) -> dict:
    n = len(games)
    summary = {k: _stats([getattr(g, k) for g in games]) for k in ("pieces_placed", "lines_cleared", "score")}
    summary.update(
        {
            "game_over_rate": sum(g.game_over for g in games) / n if n else 0.0,
            "invalid_action_rate": sum(g.invalid_action for g in games) / n if n else 0.0,
            "n_games": n,
            "max_pieces": max_pieces,
            "agent": agent_name,
        }
    )
    return summary


def evaluate(
    make_agent: Callable[[], Agent], seeds: Iterable[int], max_pieces: int, workers: int = 1
) -> EvalReport:
    seeds = list(seeds)
    if not seeds:
        raise ValueError("evaluate() needs at least one seed")
    run = partial(play_game, make_agent, max_pieces)
    if workers <= 1:
        games = [run(s) for s in seeds]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            games = list(pool.map(run, seeds, chunksize=max(1, len(seeds) // (workers * 4))))
    return EvalReport(games=games, summary=summarise(games, max_pieces, make_agent().name))

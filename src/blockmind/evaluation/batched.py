"""Batched lockstep evaluation for LLM policies (docs/sft_spec.md section 4).

Mirrors `evaluate()` (docs/evaluation_protocol.md section 3): same `GameRecord`, same
`summarise()`, same invalid-action rule. Games are advanced in lockstep: each step makes one
`policy.act_batch` call over all active games, finished games are replaced by the next pending
seed, and the returned games keep the order of `seeds`.

Differences from `evaluate()`:
- No per-game `agent.reset(seed)`. A BatchPolicy is stateless across games (see
  `blockmind.llm.policy`), so the result for a given seed depends only on the policy, not on
  which other games share the batch. Deterministic policies therefore match `evaluate()`.
- An exception raised by `act_batch` itself propagates (it is an infrastructure error and
  cannot be attributed to one game). Per-game failures are reported by returning `None`.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from blockmind.evaluation.evaluate import EvalReport, GameRecord, summarise
from blockmind.llm.policy import BatchPolicy
from blockmind.tetris import Observation, TetrisEnv

MAX_SAMPLE_REPLIES = 20


@dataclass
class _Slot:
    index: int
    seed: int
    env: TetrisEnv
    obs: Observation
    actions: list[tuple[int, int]] = field(default_factory=list)
    invalid: bool = False


def _record(slot: _Slot) -> GameRecord:
    m = slot.env.get_metrics()
    return GameRecord(
        seed=slot.seed,
        pieces_placed=m["pieces_placed"],
        lines_cleared=m["lines_cleared"],
        score=m["score"],
        game_over=m["game_over"] or slot.invalid,
        invalid_action=slot.invalid,
        final_holes=m["holes"],
        final_aggregate_height=m["aggregate_height"],
        final_bumpiness=m["bumpiness"],
        final_max_height=m["max_height"],
        actions=slot.actions,
    )


def evaluate_batched(
    policy: BatchPolicy,
    seeds: Iterable[int],
    max_pieces: int,
    batch_size: int = 64,
    progress: Callable[[int, int], None] | None = None,
) -> EvalReport:
    """Play one game per seed with up to `batch_size` games in flight.

    `progress(games_done, games_total)` is called after every lockstep step if given.
    """
    seeds = list(seeds)
    if not seeds:
        raise ValueError("evaluate_batched() needs at least one seed")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    pending = deque(enumerate(seeds))
    active: list[_Slot] = []
    games: list[GameRecord | None] = [None] * len(seeds)
    done = 0
    decisions = 0
    parse_failures = 0
    failure_samples: list[dict] = []
    ok_samples: list[dict] = []

    t0 = time.perf_counter()
    while pending or active:
        while pending and len(active) < batch_size:
            idx, seed = pending.popleft()
            env = TetrisEnv(max_pieces=max_pieces)
            active.append(_Slot(index=idx, seed=seed, env=env, obs=env.reset(seed)))

        results = policy.act_batch([s.obs for s in active])
        if len(results) != len(active):
            raise RuntimeError(f"policy returned {len(results)} results for {len(active)} observations")

        still_active: list[_Slot] = []
        for slot, (placement, raw) in zip(active, results):
            decisions += 1
            parsed_ok = placement is not None
            if not parsed_ok:
                parse_failures += 1
            sample = {"seed": slot.seed, "step": len(slot.actions), "reply": raw, "parsed_ok": parsed_ok}
            if not parsed_ok:
                if len(failure_samples) < MAX_SAMPLE_REPLIES:
                    failure_samples.append(sample)
            elif len(ok_samples) < MAX_SAMPLE_REPLIES:
                ok_samples.append(sample)

            if placement is None or placement not in slot.obs.legal_actions:
                slot.invalid = True
                games[slot.index] = _record(slot)
                done += 1
                continue
            slot.actions.append((placement.rotation, placement.column))
            result = slot.env.step(placement)
            slot.obs = result.observation
            if result.terminated or result.truncated:
                games[slot.index] = _record(slot)
                done += 1
            else:
                still_active.append(slot)
        active = still_active
        if progress is not None:
            progress(done, len(seeds))
    wall = time.perf_counter() - t0

    final = [g for g in games if g is not None]
    assert len(final) == len(seeds)
    summary = summarise(final, max_pieces, policy.name)
    summary["llm"] = {
        "parse_failures": parse_failures,
        "decisions": decisions,
        "sample_replies": (failure_samples + ok_samples)[:MAX_SAMPLE_REPLIES],
    }
    summary["wall_seconds"] = wall
    summary["decisions_per_second"] = decisions / wall if wall > 0 else 0.0
    return EvalReport(games=final, summary=summary)

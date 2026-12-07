"""Baseline A: uniform random legal action."""

from __future__ import annotations

import random

from blockmind.tetris import Observation, Placement


class RandomAgent:
    name = "random"

    def __init__(self, seed_offset: int = 0) -> None:
        self.seed_offset = seed_offset
        self._rng = random.Random(seed_offset)

    def reset(self, seed: int) -> None:
        self._rng = random.Random(seed + self.seed_offset)

    def act(self, obs: Observation) -> Placement:
        return self._rng.choice(obs.legal_actions)

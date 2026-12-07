"""Agent interface (docs/evaluation_protocol.md §2). Agents see only the Observation."""

from __future__ import annotations

from typing import Protocol

from blockmind.tetris import Observation, Placement


class Agent(Protocol):
    name: str

    def reset(self, seed: int) -> None: ...

    def act(self, obs: Observation) -> Placement: ...

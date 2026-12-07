"""Deterministic drop-only Tetris simulator. Rules: docs/rules.md (rules-v1)."""

from .board import board_features
from .environment import (
    RULES_VERSION,
    GameOverError,
    IllegalActionError,
    Observation,
    Placement,
    StepResult,
    TetrisEnv,
    legal_placements,
)
from .pieces import PIECES, piece_shape
from .render import render_observation
from .simulate import SimResult, simulate

__all__ = [
    "PIECES",
    "RULES_VERSION",
    "GameOverError",
    "IllegalActionError",
    "Observation",
    "Placement",
    "SimResult",
    "StepResult",
    "TetrisEnv",
    "board_features",
    "legal_placements",
    "piece_shape",
    "render_observation",
    "simulate",
]

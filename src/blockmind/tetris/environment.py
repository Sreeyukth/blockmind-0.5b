"""Deterministic drop-only Tetris environment (docs/rules.md, rules-v1)."""

from __future__ import annotations

import copy
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from . import board as B
from .pieces import PIECES, shape_info

RULES_VERSION = "rules-v1"


class IllegalActionError(ValueError):
    """The action is not in the current legal action list."""


class GameOverError(RuntimeError):
    """step() was called after the episode terminated or was truncated."""


@dataclass(frozen=True, order=True)
class Placement:
    rotation: int
    column: int


@dataclass(frozen=True)
class Observation:
    board: tuple[str, ...]
    current_piece: str
    next_piece: str
    legal_actions: tuple[Placement, ...]
    pieces_placed: int
    score: int
    lines_cleared: int


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    lines_cleared: int
    score_delta: int
    terminated: bool
    truncated: bool
    info: dict = field(default_factory=dict)


def legal_placements(board: Sequence[int], piece: str) -> dict[Placement, int]:
    """Deduplicated legal placements -> landing row, in (rotation, column) order (rules §4)."""
    result: dict[Placement, int] = {}
    seen: set[frozenset[tuple[int, int]]] = set()
    for rotation in range(4):
        shape = shape_info(piece, rotation)
        for column in range(B.WIDTH - shape.width + 1):
            row = B.drop_row(board, shape, column)
            cells = B.locked_cells(shape, row, column)
            if cells in seen:
                continue
            seen.add(cells)
            result[Placement(rotation, column)] = row
    return result


class TetrisEnv:
    def __init__(self, max_pieces: int | None = None) -> None:
        if max_pieces is not None and max_pieces < 1:
            raise ValueError("max_pieces must be >= 1 or None")
        self.max_pieces = max_pieces
        self._started = False

    # ----- lifecycle -------------------------------------------------------
    def reset(self, seed: int) -> Observation:
        self._seed = seed
        self._rng = random.Random(seed)
        self._queue: list[str] = []
        self._board = B.empty_board()
        self._score = 0
        self._lines = 0
        self._pieces_placed = 0
        self._terminated = False
        self._truncated = False
        self._started = True
        self._legal_cache: dict[Placement, int] | None = None
        self._draw()
        return self.get_observation()

    def clone(self) -> TetrisEnv:
        return copy.deepcopy(self)

    # ----- queries ---------------------------------------------------------
    @property
    def done(self) -> bool:
        return self._terminated or self._truncated

    def get_legal_actions(self) -> list[Placement]:
        self._require_started()
        if self.done:
            return []
        return list(self._legal())

    def get_observation(self) -> Observation:
        self._require_started()
        return Observation(
            board=B.masks_to_rows(self._board[B.HIDDEN_ROWS :]),
            current_piece=self._current,
            next_piece=self._next,
            legal_actions=tuple(self.get_legal_actions()),
            pieces_placed=self._pieces_placed,
            score=self._score,
            lines_cleared=self._lines,
        )

    def get_metrics(self) -> dict:
        self._require_started()
        feats = B.features_from_masks(self._board[B.HIDDEN_ROWS :])
        return {
            "score": self._score,
            "lines_cleared": self._lines,
            "pieces_placed": self._pieces_placed,
            "holes": feats["holes"],
            "aggregate_height": feats["aggregate_height"],
            "bumpiness": feats["bumpiness"],
            "max_height": feats["max_height"],
            "game_over": self._terminated,
            "truncated": self._truncated,
        }

    # ----- transition ------------------------------------------------------
    def step(self, action: Placement) -> StepResult:
        self._require_started()
        if self.done:
            raise GameOverError("episode is over; call reset()")
        legal = self._legal()
        if not isinstance(action, Placement) or action not in legal:
            raise IllegalActionError(f"{action!r} is not legal for piece {self._current}")

        piece = self._current
        shape = shape_info(piece, action.rotation)
        B.lock(self._board, shape, legal[action], action.column)
        cleared = B.clear_lines(self._board)
        delta = B.LINE_SCORES[cleared]
        self._score += delta
        self._lines += cleared
        self._pieces_placed += 1
        self._terminated = B.hidden_occupied(self._board)
        self._truncated = (
            not self._terminated
            and self.max_pieces is not None
            and self._pieces_placed >= self.max_pieces
        )
        self._draw()
        return StepResult(
            observation=self.get_observation(),
            lines_cleared=cleared,
            score_delta=delta,
            terminated=self._terminated,
            truncated=self._truncated,
            info={"piece": piece, "placement": action},
        )

    # ----- testing / analysis helpers --------------------------------------
    def set_board(self, rows: Sequence[str]) -> None:
        self._require_started()
        self._board = [0] * B.HIDDEN_ROWS + B.rows_to_masks(rows)
        self._legal_cache = None

    def set_pieces(self, current: str, next_piece: str) -> None:
        self._require_started()
        for p in (current, next_piece):
            if p not in PIECES:
                raise ValueError(f"unknown piece {p!r}")
        self._current = current
        self._queue[0] = next_piece
        self._next = next_piece
        self._legal_cache = None

    # ----- internals -------------------------------------------------------
    def _require_started(self) -> None:
        if not self._started:
            raise RuntimeError("call reset(seed) first")

    def _draw(self) -> None:
        while len(self._queue) < 2:
            bag = list(PIECES)
            self._rng.shuffle(bag)
            self._queue.extend(bag)
        self._current = self._queue.pop(0)
        self._next = self._queue[0]
        self._legal_cache = None

    def _legal(self) -> dict[Placement, int]:
        if self._legal_cache is None:
            self._legal_cache = legal_placements(self._board, self._current)
        return self._legal_cache

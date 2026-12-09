"""Demonstration record schema `data-v1` (docs/sft_spec.md §2). One JSON object per line."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from blockmind.tetris import Observation, Placement

DATA_VERSION = "data-v1"


@dataclass
class DemoRecord:
    id: str                         # f"{split}-{seed}-{step}"
    split: str                      # "train" | "val"
    seed: int
    step: int                       # pieces placed before this decision
    board: list[str]                # 20 visible rows, '.'/'#'
    current_piece: str
    next_piece: str
    legal_actions: list[list[int]]  # [[rotation, column], ...] in obs.legal_actions order
    teacher_action_index: int       # 0-based index into legal_actions
    teacher_scores: list[float]     # teacher value per legal action (None encoded as -1e9 for -inf)
    explored: bool                  # True if the executed action was a random exploration move
    teacher: dict                   # name, weights, lookahead, epsilon
    data_version: str = DATA_VERSION

    def to_json_dict(self) -> dict:
        return asdict(self)


def record_to_observation(rec: dict) -> Observation:
    """Rebuild the Observation the teacher saw (score/lines/pieces are not needed by the prompt)."""
    return Observation(
        board=tuple(rec["board"]),
        current_piece=rec["current_piece"],
        next_piece=rec["next_piece"],
        legal_actions=tuple(Placement(r, c) for r, c in rec["legal_actions"]),
        pieces_placed=rec["step"],
        score=0,
        lines_cleared=0,
    )

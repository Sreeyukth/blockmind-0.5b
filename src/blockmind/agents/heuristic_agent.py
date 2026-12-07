"""Baseline B: linear board-feature heuristic, optional 2-ply lookahead on the visible next piece.

value = w.lines * lines - w.holes * holes - w.aggregate_height * agg_height - w.bumpiness * bumpiness
(docs/evaluation_protocol.md §2). Ties go to the earliest action in obs.legal_actions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from blockmind.tetris import Observation, Placement
from blockmind.tetris.board import HIDDEN_ROWS, features_from_masks
from blockmind.tetris.environment import legal_placements
from blockmind.tetris.simulate import full_masks, place_masks

NEG_INF = -math.inf


@dataclass(frozen=True)
class HeuristicWeights:
    lines: float
    holes: float
    aggregate_height: float
    bumpiness: float


# Published starting point (Yiyuan Lee, 2013); re-tuned on TUNE_SEEDS, see docs/decisions.md.
DEFAULT_WEIGHTS = HeuristicWeights(lines=0.760666, holes=0.35663, aggregate_height=0.510066, bumpiness=0.184483)


class HeuristicAgent:
    def __init__(self, weights: HeuristicWeights = DEFAULT_WEIGHTS, lookahead: bool = False) -> None:
        self.weights = weights
        self.lookahead = lookahead
        self.name = "heuristic-2ply" if lookahead else "heuristic-1ply"

    def reset(self, seed: int) -> None:  # deterministic; nothing to reset
        pass

    def _value(self, masks: Sequence[int], lines: int) -> float:
        f = features_from_masks(masks[HIDDEN_ROWS:])
        w = self.weights
        return (
            w.lines * lines
            - w.holes * f["holes"]
            - w.aggregate_height * f["aggregate_height"]
            - w.bumpiness * f["bumpiness"]
        )

    def _best_followup(self, masks: list[int], piece: str, lines_so_far: int) -> float:
        best = NEG_INF
        for b, row in legal_placements(masks, piece).items():
            out, lines, topped = place_masks(masks, piece, b, row)
            if not topped:
                best = max(best, self._value(out, lines_so_far + lines))
        return best

    def scores(self, obs: Observation) -> list[float]:
        """Value of each action in obs.legal_actions order."""
        masks = full_masks(obs.board)
        rows = legal_placements(masks, obs.current_piece)
        values = []
        for a in obs.legal_actions:
            out, lines, topped = place_masks(masks, obs.current_piece, a, rows[a])
            if topped:
                values.append(NEG_INF)
            elif self.lookahead:
                values.append(self._best_followup(out, obs.next_piece, lines))
            else:
                values.append(self._value(out, lines))
        return values

    def act(self, obs: Observation) -> Placement:
        best, best_v = None, NEG_INF
        for a, v in zip(obs.legal_actions, self.scores(obs)):
            if v > best_v:
                best, best_v = a, v
        return best if best is not None else obs.legal_actions[0]

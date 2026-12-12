"""Score-seeking teacher: a 2-ply heuristic that builds for 4-line clears (docs/decisions.md D-024).

The lines-only teacher (HeuristicAgent) clears almost every line one at a time, which is near
the 500-piece line ceiling but earns about 110 points per line. This agent keeps one column
(the "well", column 9 by default) open, stacks the other nine columns flat, and is paid much
more for a 4-line clear than for smaller clears. A height penalty that grows quadratically above
`safe_height` pushes it back to survival play when the stack gets tall.

value(board after both placements) =
      sum of clear_reward(lines) over the two placements
    - holes * w.holes - bumpiness_without_well * w.bumpiness - stack_height * w.aggregate_height
    - well_height * w.well_blocked + ready_rows * w.ready_rows
    - max(0, max_height - safe_height)^2 * w.danger

clear_reward(4) = w.tetris; clear_reward(1..3) = w.small_clear * lines.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from blockmind.tetris import Observation, Placement
from blockmind.tetris.board import HIDDEN_ROWS, WIDTH, features_from_masks
from blockmind.tetris.environment import legal_placements
from blockmind.tetris.simulate import full_masks, place_masks

NEG_INF = -math.inf


@dataclass(frozen=True)
class ScoreWeights:
    tetris: float = 8.0
    small_clear: float = -0.5
    holes: float = 4.0
    bumpiness: float = 0.3
    aggregate_height: float = 0.05
    well_blocked: float = 1.5
    ready_rows: float = 0.5
    danger: float = 1.0
    safe_height: float = 10.0
    well_column: int = WIDTH - 1

    def to_dict(self) -> dict:
        return asdict(self)


class ScoreAgent:
    def __init__(self, weights: ScoreWeights = ScoreWeights(), lookahead: bool = True) -> None:
        self.weights = weights
        self.lookahead = lookahead
        self.name = "score-2ply" if lookahead else "score-1ply"
        well = weights.well_column
        self._others = [c for c in range(WIDTH) if c != well]
        self._stack_mask = ((1 << WIDTH) - 1) & ~(1 << well)
        self._well_bit = 1 << well

    def reset(self, seed: int) -> None:  # deterministic; nothing to reset
        pass

    def _clear_reward(self, lines: int) -> float:
        if lines == 4:
            return self.weights.tetris
        return self.weights.small_clear * lines

    def board_value(self, masks: Sequence[int]) -> float:
        w = self.weights
        visible = masks[HIDDEN_ROWS:]
        f = features_from_masks(visible)
        h = f["column_heights"]
        o = self._others
        bump = sum(abs(h[o[i]] - h[o[i + 1]]) for i in range(len(o) - 1))
        stack = sum(h[c] for c in o)
        ready = sum(1 for m in visible if (m & self._stack_mask) == self._stack_mask and not m & self._well_bit)
        excess = max(0.0, f["max_height"] - w.safe_height)
        return (
            -w.holes * f["holes"]
            - w.bumpiness * bump
            - w.aggregate_height * stack
            - w.well_blocked * h[w.well_column]
            + w.ready_rows * min(ready, 4)
            - w.danger * excess * excess
        )

    def _best_followup(self, masks: list[int], piece: str, reward_so_far: float) -> float:
        best = NEG_INF
        for b, row in legal_placements(masks, piece).items():
            out, lines, topped = place_masks(masks, piece, b, row)
            if not topped:
                best = max(best, reward_so_far + self._clear_reward(lines) + self.board_value(out))
        return best

    def scores(self, obs: Observation) -> list[float]:
        """Value of each action in obs.legal_actions order."""
        masks = full_masks(obs.board)
        rows = legal_placements(masks, obs.current_piece)
        values = []
        for a in obs.legal_actions:
            out, lines, topped = place_masks(masks, obs.current_piece, a, rows[a])
            r = self._clear_reward(lines)
            if topped:
                values.append(NEG_INF)
            elif self.lookahead:
                v = self._best_followup(out, obs.next_piece, r)
                # no legal follow-up without topping out: still rank by the board itself
                values.append(v if v > NEG_INF else r + self.board_value(out) - 1e6)
            else:
                values.append(r + self.board_value(out))
        return values

    def act(self, obs: Observation) -> Placement:
        best, best_v = None, NEG_INF
        for a, v in zip(obs.legal_actions, self.scores(obs)):
            if v > best_v:
                best, best_v = a, v
        return best if best is not None else obs.legal_actions[0]

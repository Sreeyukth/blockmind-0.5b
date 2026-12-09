"""Model prompt and response formats (docs/sft_spec.md §1).

`prompt-v1`: board, pieces and the numbered legal actions.  The board is written one token per
cell ('. . # #'): Qwen's tokenizer merges runs such as '......' into single tokens, which hides
column positions (decisions.md D-010).

`prompt-v2` (decisions.md D-018): prompt-v1 plus the board's column heights and hole count, and,
for every legal action, the outcome of placing the current piece there: lines cleared, holes,
aggregate height and bumpiness of the resulting board, and whether it tops out.
These are the raw quantities the heuristic teacher scores, with no weights and no ranking; the
model still has to learn how to trade them off and how to use the next piece (the teacher is
2-ply).  The reply format is the same for both versions.
"""

from __future__ import annotations

import json
import re

from blockmind.tetris import Observation, Placement

PROMPT_VERSION = "prompt-v1"  # default version
PROMPT_VERSIONS = ("prompt-v1", "prompt-v2")

SYSTEM_PROMPT = "You are a Tetris placement policy. Reply with JSON only."

_RESPONSE_RE = re.compile(r'^\s*\{\s*"action"\s*:\s*(\d+)\s*\}\s*$')


def _check_version(version: str) -> None:
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}; expected one of {PROMPT_VERSIONS}")


def action_outcomes(obs: Observation) -> list[dict]:
    """For each legal action (in obs order): features of the board after placing the current piece."""
    from blockmind.tetris.board import HIDDEN_ROWS, features_from_masks
    from blockmind.tetris.environment import legal_placements
    from blockmind.tetris.simulate import full_masks, place_masks

    masks = full_masks(obs.board)
    rows = legal_placements(masks, obs.current_piece)
    out = []
    for a in obs.legal_actions:
        after, cleared, topped = place_masks(masks, obs.current_piece, a, rows[a])
        f = features_from_masks(after[HIDDEN_ROWS:])
        out.append({"lines": cleared, "holes": f["holes"], "agg_height": f["aggregate_height"],
                    "bumpiness": f["bumpiness"], "max_height": f["max_height"], "top_out": topped})
    return out


def _format_prompt_v2(obs: Observation) -> str:
    from blockmind.tetris.board import board_features

    feats = board_features(obs.board)
    actions = [
        f"{i}: rot={a.rotation} col={a.column} lines={o['lines']} holes={o['holes']} "
        f"height={o['agg_height']} bump={o['bumpiness']}"
        + (" TOP_OUT" if o["top_out"] else "")
        for i, (a, o) in enumerate(zip(obs.legal_actions, action_outcomes(obs)), start=1)
    ]
    lines = [
        "GAME: TETRIS",
        "BOARD: 10 columns x 20 rows, top row first. '.' is empty, '#' is filled.",
        "",
        "COLUMNS:",
        " ".join(str(c) for c in range(10)),
        "BOARD:",
        *(" ".join(row) for row in obs.board),
        "",
        "COLUMN_HEIGHTS: " + " ".join(str(h) for h in feats["column_heights"]),
        f"HOLES: {feats['holes']}",
        "",
        f"CURRENT_PIECE: {obs.current_piece}",
        f"NEXT_PIECE: {obs.next_piece}",
        "",
        "LEGAL_ACTIONS: rot=rotation, col=column, then the board after placing CURRENT_PIECE:",
        "lines=lines cleared, holes=holes, height=sum of column heights, bump=bumpiness, TOP_OUT=game over.",
        *actions,
        "",
        'Reply with {"action": <ID>} using one ID from LEGAL_ACTIONS.',
    ]
    return "\n".join(lines)


def format_prompt(obs: Observation, version: str = PROMPT_VERSION) -> str:
    _check_version(version)
    if version == "prompt-v2":
        return _format_prompt_v2(obs)
    lines = [
        "GAME: TETRIS",
        "BOARD: 10 columns x 20 rows, top row first. '.' is empty, '#' is filled.",
        "",
        "COLUMNS:",
        " ".join(str(c) for c in range(10)),
        "BOARD:",
        *(" ".join(row) for row in obs.board),
        "",
        f"CURRENT_PIECE: {obs.current_piece}",
        f"NEXT_PIECE: {obs.next_piece}",
        "",
        "LEGAL_ACTIONS:",
        *(f"{i}: rotation={a.rotation}, column={a.column}" for i, a in enumerate(obs.legal_actions, start=1)),
        "",
        'Reply with {"action": <ID>} using one ID from LEGAL_ACTIONS.',
    ]
    return "\n".join(lines)


def format_response(action_id: int) -> str:
    """action_id is 1-based, as shown in LEGAL_ACTIONS."""
    return json.dumps({"action": action_id})


def build_messages(obs: Observation, action_id: int | None = None, version: str = PROMPT_VERSION) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": format_prompt(obs, version)}]
    if action_id is not None:
        msgs.append({"role": "assistant", "content": format_response(action_id)})
    return msgs


def parse_response(text: str, n_actions: int) -> int | None:
    """Strict parse. Returns the 1-based action ID, or None if malformed or out of range."""
    m = _RESPONSE_RE.match(text)
    if not m:
        return None
    k = int(m.group(1))
    return k if 1 <= k <= n_actions else None


def response_to_placement(text: str, obs: Observation) -> Placement | None:
    k = parse_response(text, len(obs.legal_actions))
    return None if k is None else obs.legal_actions[k - 1]

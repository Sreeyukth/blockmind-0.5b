"""Validate demonstration files and report cross-split overlap (docs/sft_spec.md §2).

    uv run python -m blockmind.data.validate data/raw/train.jsonl data/raw/val.jsonl --out data/raw/validation_summary.json

Checks every record: schema, board shape, split/seed membership, legal_actions equal to the
simulator's legal list for that board and piece, teacher index is the argmax of teacher_scores,
and the prompt builds and round-trips (the reply for the teacher index parses back to it).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from blockmind.data.generate import SPLIT_SEEDS, state_key, teacher_argmax
from blockmind.data.schema import DATA_VERSION, record_to_observation
from blockmind.prompting import format_prompt, format_response, parse_response
from blockmind.tetris import TetrisEnv

REQUIRED = {"id", "split", "seed", "step", "board", "current_piece", "next_piece", "legal_actions",
            "teacher_action_index", "teacher_scores", "explored", "teacher", "data_version"}


def check_record(rec: dict, env: TetrisEnv) -> list[str]:
    errs = []
    missing = REQUIRED - rec.keys()
    if missing:
        return [f"missing keys {sorted(missing)}"]
    if rec["data_version"] != DATA_VERSION:
        errs.append("data_version")
    if rec["seed"] not in SPLIT_SEEDS[rec["split"]]:
        errs.append("seed outside split range")
    env.set_board(rec["board"])
    env.set_pieces(rec["current_piece"], rec["next_piece"])
    legal = [[a.rotation, a.column] for a in env.get_legal_actions()]
    if legal != rec["legal_actions"]:
        errs.append("legal_actions mismatch")
    if len(rec["teacher_scores"]) != len(legal):
        errs.append("teacher_scores length")
    idx = rec["teacher_action_index"]
    if not 0 <= idx < len(legal) or idx != teacher_argmax(rec["teacher_scores"]):
        errs.append("teacher index not argmax")
    obs = record_to_observation(rec)
    format_prompt(obs)
    if parse_response(format_response(idx + 1), len(legal)) != idx + 1:
        errs.append("response round-trip")
    return errs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    env = TetrisEnv()
    env.reset(0)
    keys: dict[str, set] = {}
    summary: dict = {"files": {}}
    for path in args.files:
        n, bad, examples = 0, 0, []
        ks = set()
        within_dupes = 0
        split = None
        for line in path.open():
            rec = json.loads(line)
            split = rec.get("split")
            n += 1
            errs = check_record(rec, env)
            if errs:
                bad += 1
                if len(examples) < 5:
                    examples.append({"id": rec.get("id"), "errors": errs})
            k = state_key(rec)
            within_dupes += k in ks
            ks.add(k)
        keys[str(split)] = keys.get(str(split), set()) | ks
        summary["files"][str(path)] = {"split": split, "records": n, "invalid": bad,
                                       "within_split_duplicates": within_dupes, "examples": examples}
    if "train" in keys and "val" in keys:
        overlap = keys["train"] & keys["val"]
        summary["val_states_also_in_train"] = len(overlap)
        summary["val_overlap_fraction"] = len(overlap) / max(1, len(keys["val"]))
    summary["ok"] = all(f["invalid"] == 0 and f["within_split_duplicates"] == 0 for f in summary["files"].values())
    text = json.dumps(summary, indent=1)
    if args.out:
        args.out.write_text(text)
    print(text)
    if not summary["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

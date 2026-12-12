"""Generate teacher demonstrations (docs/sft_spec.md §2, data-v1).

    uv run python -m blockmind.data.generate --split train --n-seeds 1000 --out data/raw/train.jsonl

Per seed: play up to --max-pieces pieces. At every decision record the teacher's choice (label).
The executed move is the teacher's choice, or with probability --epsilon a uniform random legal move
(explored=True), so the data covers messier boards than pure teacher play reaches.
With --behaviour lines2ply the non-exploration move comes from the tuned lines teacher instead,
while the label stays the --teacher choice (states the SFT model visits, labelled by the score
teacher; D-025).
Exact duplicate states (board, current, next) are removed within the split, keeping the first.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

from blockmind.agents import HeuristicAgent, HeuristicWeights
from blockmind.agents.score_agent import ScoreAgent, ScoreWeights
from blockmind.data.schema import DATA_VERSION, DemoRecord
from blockmind.seeds import DATA_TRAIN_SEEDS, DATA_VAL_SEEDS
from blockmind.tetris import TetrisEnv

SPLIT_SEEDS = {"train": DATA_TRAIN_SEEDS, "val": DATA_VAL_SEEDS}
NEG = -1e9  # JSON-safe stand-in for -inf
DEFAULT_TUNING = {
    "1ply": Path("results/m2/tuning_summary.json"),
    "2ply": Path("results/m2/tuning_summary.json"),
    "score2ply": Path("results/m4/score_teacher_selection_summary.json"),
}


def make_teacher(cfg: dict):
    if cfg["name"].startswith("score"):
        return ScoreAgent(ScoreWeights(**cfg["weights"]), lookahead=cfg["lookahead"])
    return HeuristicAgent(HeuristicWeights(**cfg["weights"]), lookahead=cfg["lookahead"])


def teacher_argmax(scores: list[float]) -> int:
    """First index of the maximum; same tie-break as HeuristicAgent.act. All -inf -> 0."""
    best_i, best_v = 0, -math.inf
    for i, v in enumerate(scores):
        if v > best_v:
            best_i, best_v = i, v
    return best_i


def play_seed(
    teacher_cfg: dict, split: str, max_pieces: int, epsilon: float, seed: int, behaviour_cfg: dict | None = None
) -> list[dict]:
    agent = make_teacher(teacher_cfg)
    driver = make_teacher(behaviour_cfg) if behaviour_cfg else None
    explore_rng = random.Random(seed * 7919 + 17)
    env = TetrisEnv(max_pieces=max_pieces)
    obs = env.reset(seed)
    out = []
    while True:
        scores = agent.scores(obs)
        idx = teacher_argmax(scores)
        explored = explore_rng.random() < epsilon
        out.append(
            DemoRecord(
                id=f"{split}-{seed}-{obs.pieces_placed}",
                split=split,
                seed=seed,
                step=obs.pieces_placed,
                board=list(obs.board),
                current_piece=obs.current_piece,
                next_piece=obs.next_piece,
                legal_actions=[[a.rotation, a.column] for a in obs.legal_actions],
                teacher_action_index=idx,
                teacher_scores=[round(s, 4) if s != -math.inf else NEG for s in scores],
                explored=explored,
                teacher=teacher_cfg
                | {"epsilon": epsilon}
                | ({"behaviour": behaviour_cfg["name"]} if behaviour_cfg else {}),
            ).to_json_dict()
        )
        if explored:
            action = explore_rng.choice(obs.legal_actions)
        elif driver is not None:
            action = driver.act(obs)
        else:
            action = obs.legal_actions[idx]
        res = env.step(action)
        obs = res.observation
        if res.terminated or res.truncated:
            return out


def state_key(rec: dict) -> tuple:
    return (tuple(rec["board"]), rec["current_piece"], rec["next_piece"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLIT_SEEDS), required=True)
    ap.add_argument("--n-seeds", type=int, required=True)
    ap.add_argument("--max-pieces", type=int, default=150)
    ap.add_argument("--epsilon", type=float, default=0.1)
    ap.add_argument("--teacher", choices=["1ply", "2ply", "score2ply"], required=True)
    ap.add_argument("--tuning", type=Path, default=None, help="default depends on --teacher")
    ap.add_argument("--behaviour", choices=["teacher", "lines2ply"], default="teacher")
    ap.add_argument("--seed-start", type=int, default=None, help="first seed of the split to use")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tuning = args.tuning or DEFAULT_TUNING[args.teacher]
    weights = json.loads(tuning.read_text())["selected_weights"]
    if args.teacher == "score2ply":
        teacher_cfg = {"name": "score-2ply-tuned", "weights": weights, "lookahead": True}
    else:
        teacher_cfg = {"name": f"heuristic-{args.teacher}-tuned", "weights": weights, "lookahead": args.teacher == "2ply"}
    behaviour_cfg = None
    if args.behaviour == "lines2ply":
        lines_w = json.loads(DEFAULT_TUNING["2ply"].read_text())["selected_weights"]
        behaviour_cfg = {"name": "heuristic-2ply-tuned", "weights": lines_w, "lookahead": True}
    pool_seeds = SPLIT_SEEDS[args.split]
    start = pool_seeds[0] if args.seed_start is None else args.seed_start
    if start not in pool_seeds:
        raise SystemExit(f"--seed-start {start} is outside the {args.split} seed range")
    seeds = list(range(start, start + args.n_seeds))
    if seeds[-1] not in pool_seeds:
        raise SystemExit("--n-seeds runs past the end of the split's seed range")
    t0 = time.time()
    run = partial(play_seed, teacher_cfg, args.split, args.max_pieces, args.epsilon, behaviour_cfg=behaviour_cfg)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        per_seed = list(pool.map(run, seeds, chunksize=4))

    seen: set = set()
    kept, dupes = [], 0
    for recs in per_seed:
        for r in recs:
            k = state_key(r)
            if k in seen:
                dupes += 1
                continue
            seen.add(k)
            kept.append(r)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in kept:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")

    heights = sorted(max((20 - i for i, row in enumerate(r["board"]) if "#" in row), default=0) for r in kept)
    report = {
        "data_version": DATA_VERSION,
        "args": {k: str(v) for k, v in vars(args).items()},
        "teacher": teacher_cfg,
        "behaviour": behaviour_cfg["name"] if behaviour_cfg else "teacher",
        "seed_range": [seeds[0], seeds[-1]],
        "games": len(per_seed),
        "decisions_total": sum(map(len, per_seed)),
        "duplicates_removed": dupes,
        "records": len(kept),
        "explored_fraction": sum(r["explored"] for r in kept) / len(kept),
        "games_topped_out": sum(len(recs) < args.max_pieces for recs in per_seed),
        "piece_counts": dict(Counter(r["current_piece"] for r in kept)),
        "stack_height_quantiles": {q: heights[int(q * (len(heights) - 1))] for q in (0.1, 0.5, 0.9, 0.99)},
        "wall_seconds": round(time.time() - t0, 1),
    }
    args.out.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

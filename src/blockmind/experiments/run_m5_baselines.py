"""M5 non-LLM baselines on the final TEST seeds (decisions.md D-027).

    uv run python -m blockmind.experiments.run_m5_baselines --allow-test-seeds

Plays random, the tuned 1-ply and 2-ply heuristics (the 2-ply one is the lines teacher) and the
score teacher (D-024) on the same TEST_SEEDS as the LLM evaluation: N seeds from --seed-offset
(default: the first 100, 500 pieces each, D-027; the long-game test D-029 uses offset 100).
Writes <label>_test<N>.json (per-game records incl. actions) and baselines_test<N>_summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

from blockmind.agents import HeuristicAgent, HeuristicWeights, RandomAgent
from blockmind.agents.score_agent import ScoreAgent, ScoreWeights
from blockmind.evaluation import evaluate
from blockmind.seeds import TEST_SEEDS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="use N TEST_SEEDS, starting at --seed-offset")
    ap.add_argument("--seed-offset", type=int, default=0, help="index of the first TEST seed used")
    ap.add_argument("--max-pieces", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lines-tuning", type=Path, default=Path("results/m2/tuning_summary.json"))
    ap.add_argument("--score-tuning", type=Path, default=Path("results/m4/score_teacher_selection_summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/m5"))
    ap.add_argument("--allow-test-seeds", action="store_true")
    args = ap.parse_args(argv)
    if not args.allow_test_seeds:
        print("error: TEST_SEEDS are reserved for the final M5 evaluation; refusing without --allow-test-seeds.",
              file=sys.stderr)
        return 2

    lines_w = HeuristicWeights(**json.loads(args.lines_tuning.read_text())["selected_weights"])
    score_w = ScoreWeights(**json.loads(args.score_tuning.read_text())["selected_weights"])
    seeds = list(TEST_SEEDS)[args.seed_offset : args.seed_offset + args.n] if args.seed_offset >= 0 else []
    if not seeds:
        print("error: no seeds selected (check --n and --seed-offset)", file=sys.stderr)
        return 2
    runs = [
        ("random", RandomAgent),
        ("heuristic-1ply-tuned", partial(HeuristicAgent, lines_w)),
        ("lines-teacher-2ply", partial(HeuristicAgent, lines_w, lookahead=True)),
        ("score-teacher-2ply", partial(ScoreAgent, score_w)),
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for label, factory in runs:
        t0 = time.time()
        report = evaluate(factory, seeds, max_pieces=args.max_pieces, workers=args.workers)
        report.summary.update({"label": label, "seed_set": f"TEST_SEEDS[{args.seed_offset}:{args.seed_offset + len(seeds)}]",
                               "wall_seconds": round(time.time() - t0, 1)})
        report.to_json(args.out_dir / f"{label}_test{len(seeds)}.json")
        summaries.append(report.summary)
        s = report.summary
        print(f"{label}: lines {s['lines_cleared']['mean']:.1f} score {s['score']['mean']:.0f} "
              f"pieces {s['pieces_placed']['mean']:.1f} game_over {s['game_over_rate']:.3f} "
              f"({s['wall_seconds']}s)", flush=True)
    (args.out_dir / f"baselines_test{len(seeds)}_summary.json").write_text(
        json.dumps({"lines_weights": lines_w.__dict__, "score_weights": score_w.to_dict(), "runs": summaries},
                   indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

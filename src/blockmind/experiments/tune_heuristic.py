"""Tune HeuristicAgent (1-ply) weights on TUNE_SEEDS only (docs/decisions.md D-008).

Only weight ratios matter for argmax, so candidates are normalised to unit L2 norm.
Search: default weights + N log-normal multiplicative perturbations (fixed RNG seed),
scored on the first `search_seeds` TUNE seeds; the top `confirm` candidates are re-scored
on all TUNE seeds and the best by mean lines cleared is selected.

    uv run python -m blockmind.experiments.tune_heuristic --out results/m2/tuning_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

from blockmind.agents import DEFAULT_WEIGHTS, HeuristicAgent, HeuristicWeights
from blockmind.evaluation import evaluate
from blockmind.seeds import TUNE_SEEDS


def normalise(w: HeuristicWeights) -> HeuristicWeights:
    v = asdict(w)
    n = math.sqrt(sum(x * x for x in v.values()))
    return HeuristicWeights(**{k: round(x / n, 6) for k, x in v.items()})


def score(w: HeuristicWeights, seeds, max_pieces: int, workers: int) -> dict:
    r = evaluate(partial(HeuristicAgent, w), seeds, max_pieces=max_pieces, workers=workers)
    s = r.summary
    return {
        "lines_mean": s["lines_cleared"]["mean"],
        "lines_ci95": s["lines_cleared"]["ci95"],
        "pieces_mean": s["pieces_placed"]["mean"],
        "game_over_rate": s["game_over_rate"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=int, default=40)
    ap.add_argument("--search-seeds", type=int, default=50)
    ap.add_argument("--confirm", type=int, default=3)
    ap.add_argument("--max-pieces", type=int, default=2000)
    ap.add_argument("--sigma", type=float, default=0.35)
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("results/m2/tuning_summary.json"))
    args = ap.parse_args()

    rng = random.Random(args.rng_seed)
    base = normalise(DEFAULT_WEIGHTS)
    cands = [base] + [
        normalise(HeuristicWeights(**{k: v * math.exp(rng.gauss(0, args.sigma)) for k, v in asdict(base).items()}))
        for _ in range(args.candidates)
    ]
    search_seeds = list(TUNE_SEEDS)[: args.search_seeds]
    t0 = time.time()
    rows = []
    for i, w in enumerate(cands):
        s = score(w, search_seeds, args.max_pieces, args.workers)
        rows.append({"id": i, "weights": asdict(w), "search": s})
        print(f"[{i:2d}] {asdict(w)} lines={s['lines_mean']:.1f}±{s['lines_ci95']:.1f} go={s['game_over_rate']:.2f}", flush=True)

    ranked = sorted(rows, key=lambda r: -r["search"]["lines_mean"])
    finalists = ranked[: args.confirm]
    if rows[0] not in finalists:
        finalists.append(rows[0])  # always confirm the default for comparison
    for r in finalists:
        r["confirm"] = score(HeuristicWeights(**r["weights"]), list(TUNE_SEEDS), args.max_pieces, args.workers)
        print(f"confirm [{r['id']:2d}] lines={r['confirm']['lines_mean']:.1f}±{r['confirm']['lines_ci95']:.1f}", flush=True)
    best = max(finalists, key=lambda r: r["confirm"]["lines_mean"])

    out = {
        "procedure": vars(args) | {"out": str(args.out), "seed_set": "TUNE_SEEDS", "objective": "mean lines cleared"},
        "default_id": 0,
        "selected_id": best["id"],
        "selected_weights": best["weights"],
        "candidates": rows,
        "cpu_seconds_wall": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print("selected", best["id"], best["weights"], "->", args.out)


if __name__ == "__main__":
    main()

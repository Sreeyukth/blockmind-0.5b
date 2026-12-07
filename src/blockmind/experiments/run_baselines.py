"""M2 baseline benchmark on DEV_SEEDS (docs/evaluation_protocol.md §4).

    uv run python -m blockmind.experiments.run_baselines --tuning results/m2/tuning_summary.json

Writes, under --out-dir:
  <agent>@<horizon>.json      raw per-game records incl. actions (not committed)
  baselines_summary.json      summaries for all runs (committed)
  baselines_summary.md        table for docs (committed)
  example_trajectory.txt      first moves of one heuristic game, rendered (committed)
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

from blockmind.agents import DEFAULT_WEIGHTS, HeuristicAgent, HeuristicWeights, RandomAgent
from blockmind.evaluation import evaluate
from blockmind.seeds import DEV_SEEDS
from blockmind.tetris import TetrisEnv


def example_trajectory(make_agent, seed: int, moves: int) -> str:
    env, agent = TetrisEnv(), make_agent()
    agent.reset(seed)
    obs = env.reset(seed)
    out = []
    for i in range(moves):
        a = agent.act(obs)
        out.append(f"--- move {i + 1}: piece {obs.current_piece}, chosen {a} ---\n" + "\n".join(obs.board))
        obs = env.step(a).observation
    out.append("--- final board ---\n" + "\n".join(obs.board) + f"\nmetrics: {env.get_metrics()}")
    return "\n\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tuning", type=Path, default=Path("results/m2/tuning_summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/m2"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    tuned = HeuristicWeights(**json.loads(args.tuning.read_text())["selected_weights"])
    dev = list(DEV_SEEDS)
    # (label, factory, seeds, max_pieces)
    runs = [
        ("random", RandomAgent, dev, 500),
        ("heuristic-1ply-default", partial(HeuristicAgent, DEFAULT_WEIGHTS), dev, 500),
        ("heuristic-1ply-tuned", partial(HeuristicAgent, tuned), dev, 500),
        ("heuristic-2ply-tuned", partial(HeuristicAgent, tuned, lookahead=True), dev, 500),
        # Long horizon: teacher strength beyond the 500-piece comparison horizon.
        ("heuristic-1ply-tuned", partial(HeuristicAgent, tuned), dev[:200], 5000),
        ("heuristic-2ply-tuned", partial(HeuristicAgent, tuned, lookahead=True), dev[:50], 5000),
    ]
    summaries = []
    for label, factory, seeds, horizon in runs:
        t0 = time.time()
        report = evaluate(factory, seeds, max_pieces=horizon, workers=args.workers)
        wall = round(time.time() - t0, 1)
        report.summary.update({"label": label, "seed_set": f"DEV_SEEDS[:{len(seeds)}]", "wall_seconds": wall})
        report.to_json(args.out_dir / f"{label}@{horizon}.json")
        summaries.append(report.summary)
        s = report.summary
        print(f"{label}@{horizon} n={len(seeds)} lines={s['lines_cleared']['mean']:.1f}±{s['lines_cleared']['ci95']:.1f} "
              f"pieces={s['pieces_placed']['mean']:.1f} game_over={s['game_over_rate']:.3f} ({wall}s)", flush=True)

    (args.out_dir / "baselines_summary.json").write_text(
        json.dumps({"tuned_weights": tuned.__dict__, "runs": summaries}, indent=1)
    )
    hdr = "| Agent | Horizon | Games | Lines (mean ± 95% CI) | Score (mean ± 95% CI) | Pieces (mean) | Game-over rate | Invalid rate |\n|---|---|---|---|---|---|---|---|\n"
    body = "".join(
        f"| {s['label']} | {s['max_pieces']} | {s['n_games']} | {s['lines_cleared']['mean']:.1f} ± {s['lines_cleared']['ci95']:.1f} "
        f"| {s['score']['mean']:.0f} ± {s['score']['ci95']:.0f} | {s['pieces_placed']['mean']:.1f} | {s['game_over_rate']:.3f} "
        f"| {s['invalid_action_rate']:.3f} |\n"
        for s in summaries
    )
    (args.out_dir / "baselines_summary.md").write_text(hdr + body)
    (args.out_dir / "example_trajectory.txt").write_text(
        example_trajectory(partial(HeuristicAgent, tuned), dev[0], moves=12)
    )
    print(hdr + body)


if __name__ == "__main__":
    main()

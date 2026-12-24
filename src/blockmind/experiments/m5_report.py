"""M5 report: tables, figure and sample trajectories from the TEST-seed runs (decisions.md D-027).

    uv run python -m blockmind.experiments.m5_report
    uv run python -m blockmind.experiments.m5_report --dir results/m5_long --n 40 --decision D-029

Reads results/m5/<label>_test<N>.json for every agent present, replays every game from its recorded
actions (the replayed lines and score must match the record, or the report stops), and writes:
  m5_summary.json / m5_summary.md   per-agent table + paired comparisons
  m5_results.svg                    score / lines / pieces, mean with 95% CI, one panel each
  sample_trajectories.txt           boards of both LLMs on the same seed, and a lost game
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from blockmind.tetris import TetrisEnv

# (file label, display name, trained LLM?)
AGENTS = [
    ("random", "Random", False),
    ("heuristic-1ply-tuned", "Heuristic 1-ply (tuned)", False),
    ("lines-teacher-2ply", "Lines teacher (2-ply heuristic)", False),
    ("score-teacher-2ply", "Score teacher (2-ply)", False),
    ("sft_main_v2", "BlockMind SFT (main)", True),
    ("sft_score", "BlockMind score-SFT", True),
]
SNAPSHOTS = (100, 300)


def replay(seed: int, actions: list[list[int]], max_pieces: int, snapshots=SNAPSHOTS):
    env = TetrisEnv(max_pieces=max_pieces)
    obs = env.reset(seed)
    clears = {1: 0, 2: 0, 3: 0, 4: 0}
    boards = {}
    for i, (rot, col) in enumerate(actions, start=1):
        action = next(a for a in obs.legal_actions if (a.rotation, a.column) == (rot, col))
        result = env.step(action)
        obs = result.observation
        if result.lines_cleared:
            clears[result.lines_cleared] += 1
        if i in snapshots:
            boards[i] = obs.board
    boards["final"] = obs.board
    return env.get_metrics(), clears, boards


def paired(a: list[float], b: list[float]) -> dict:
    d = [x - y for x, y in zip(a, b, strict=True)]
    sd = statistics.pstdev(d)
    return {"mean_diff": statistics.fmean(d), "ci95": 1.96 * sd / math.sqrt(len(d)),
            "a_higher": sum(x > 0 for x in d), "equal": sum(x == 0 for x in d), "b_higher": sum(x < 0 for x in d)}


def load(out_dir: Path, n: int) -> dict:
    agents = {}
    for label, name, is_llm in AGENTS:
        path = out_dir / f"{label}_test{n}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        games = sorted(data["games"], key=lambda g: g["seed"])
        max_pieces = data["summary"]["max_pieces"]
        clears = {1: 0, 2: 0, 3: 0, 4: 0}
        for g in games:
            m, c, g["_boards"] = replay(g["seed"], g["actions"], max_pieces)
            if (m["lines_cleared"], m["score"], m["pieces_placed"]) != (g["lines_cleared"], g["score"], g["pieces_placed"]):
                raise SystemExit(f"replay mismatch: {label} seed {g['seed']}: {m} vs record")
            for k in clears:
                clears[k] += c[k]
        agents[label] = {"name": name, "max_pieces": max_pieces, "llm": is_llm, "summary": data["summary"], "games": games,
                         "clears_per_game": {k: v / len(games) for k, v in clears.items()}}
    # Paired comparisons need every agent on the same seeds and horizon.
    setups = {(tuple(g["seed"] for g in a["games"]), a["max_pieces"]) for a in agents.values()}
    if len(setups) > 1:
        raise SystemExit(f"agents in {out_dir} were not run on the same seeds and max_pieces")
    return agents


def stats(values: list[float]) -> dict:
    sd = statistics.pstdev(values)
    return {"mean": statistics.fmean(values), "ci95": 1.96 * sd / math.sqrt(len(values))}


def table(agents: dict) -> tuple[list[dict], str]:
    rows = []
    for label, a in agents.items():
        g = a["games"]
        lines, score = [x["lines_cleared"] for x in g], [x["score"] for x in g]
        llm = a["summary"].get("llm", {})
        rows.append({
            "label": label, "name": a["name"], "n_games": len(g),
            "lines": stats(lines), "score": stats(score), "pieces": stats([x["pieces_placed"] for x in g]),
            "game_over_rate": sum(x["game_over"] for x in g) / len(g),
            "invalid_action_rate": sum(x["invalid_action"] for x in g) / len(g),
            "four_line_clears_per_game": a["clears_per_game"][4],
            "points_per_line": sum(score) / sum(lines) if sum(lines) else 0.0,
            "final_max_height": statistics.fmean(x["final_max_height"] for x in g),
            "final_holes": statistics.fmean(x["final_holes"] for x in g),
            "parse_failures": llm.get("parse_failures"), "decisions": llm.get("decisions"),
        })
    md = ("| Agent | Lines (mean ± 95% CI) | Score (mean ± 95% CI) | Pieces | Game over | Invalid | "
          "4-line clears / game | Points / line | Final max height | Final holes |\n|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        md += (f"| {r['name']} | {r['lines']['mean']:.1f} ± {r['lines']['ci95']:.1f} | "
               f"{r['score']['mean']:,.0f} ± {r['score']['ci95']:,.0f} | {r['pieces']['mean']:.1f} | "
               f"{r['game_over_rate']:.0%} | {r['invalid_action_rate']:.0%} | {r['four_line_clears_per_game']:.1f} | "
               f"{r['points_per_line']:.0f} | {r['final_max_height']:.1f} | {r['final_holes']:.1f} |\n")
    return rows, md


COMPARISONS = [  # (a, b, metrics): a minus b, per seed
    ("sft_main_v2", "lines-teacher-2ply", ("lines_cleared", "score")),
    ("sft_score", "score-teacher-2ply", ("lines_cleared", "score")),
    ("sft_score", "sft_main_v2", ("lines_cleared", "score")),
]


def comparisons(agents: dict) -> tuple[list[dict], str]:
    out, md = [], ("| A − B | Metric | Mean difference ± 95% CI | Seeds A higher / equal / B higher |\n"
                   "|---|---|---|---|\n")
    for a, b, metrics in COMPARISONS:
        if a not in agents or b not in agents:
            continue
        for m in metrics:
            p = paired([g[m] for g in agents[a]["games"]], [g[m] for g in agents[b]["games"]])
            out.append({"a": a, "b": b, "metric": m, **p})
            md += (f"| {agents[a]['name']} − {agents[b]['name']} | {m.replace('_', ' ')} | "
                   f"{p['mean_diff']:+,.1f} ± {p['ci95']:,.1f} | {p['a_higher']} / {p['equal']} / {p['b_higher']} |\n")
    return out, md


def svg(rows: list[dict], max_pieces: int = 500) -> str:
    """Three small-multiple panels, one per metric (no shared or dual axis): dot = mean, bar = 95% CI.

    Axes end at what the horizon allows: max_pieces pieces, 0.4 lines per piece (4 cells per piece,
    10 per line) and 80 points per piece (40,000 at 500 pieces, above every agent so far)."""
    panels = [("score", "Score", 80 * max_pieces), ("lines", "Lines cleared", max_pieces * 4 // 10),
              ("pieces", "Pieces placed", max_pieces)]
    n_games = rows[0]["n_games"] if rows else 0
    label_w, panel_w, gap, row_h, top, bottom = 230, 220, 48, 34, 80, 40
    width = label_w + len(panels) * panel_w + (len(panels) - 1) * gap + 24
    height = top + len(rows) * row_h + bottom
    s = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
         'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="12" role="img" '
         'aria-label="M5 test results: mean score, lines and pieces per agent with 95% confidence intervals">'),
         ("<style>.bg{fill:#ffffff}.t1{fill:#191919}.t2{fill:#666666}.grid{stroke:#e5e5e5}.axis{stroke:#bdbdbd}"
         ".llm{fill:#257de0;stroke:#257de0}.base{fill:#8a8a8a;stroke:#8a8a8a}.ring{stroke:#ffffff}"
         "@media (prefers-color-scheme: dark){.bg{fill:#191919}.t1{fill:#efefef}.t2{fill:#9c9c9c}"
         ".grid{stroke:#333333}.axis{stroke:#555555}.llm{fill:#338ced;stroke:#338ced}.base{fill:#8f8f8f;stroke:#8f8f8f}"
         ".ring{stroke:#191919}}</style>"),
         f'<rect class="bg" width="{width}" height="{height}"/>',
         (f'<text class="t1" x="16" y="22" font-size="14" font-weight="600">Final test: {n_games} held-out games, '
         f'{max_pieces:,} pieces max</text>'),
         '<text class="t2" x="16" y="40">Dot = mean, bar = 95% CI. Blue = trained 0.5B model, grey = non-LLM baseline.</text>']
    for i, r in enumerate(rows):
        y = top + i * row_h + row_h / 2
        s.append(f'<text class="t1" x="16" y="{y + 4:.1f}">{r["name"]}</text>')
    for p, (key, title, vmax) in enumerate(panels):
        x0 = label_w + p * (panel_w + gap)
        sx = lambda v, x0=x0, vmax=vmax: x0 + panel_w * max(0.0, min(v, vmax)) / vmax
        s.append(f'<text class="t1" x="{x0}" y="{top - 8}" font-weight="600">{title}</text>')
        for k in range(5):
            v = vmax * k / 4
            s.append(f'<line class="grid" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{top}" y2="{top + len(rows) * row_h}"/>')
            s.append(f'<text class="t2" x="{sx(v):.1f}" y="{top + len(rows) * row_h + 16}" text-anchor="middle">'
                     f'{v:,.0f}</text>')
        s.append(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top}" y2="{top + len(rows) * row_h}"/>')
        for i, r in enumerate(rows):
            y = top + i * row_h + row_h / 2
            m, c = r[key]["mean"], r[key]["ci95"]
            cls = "llm" if r["label"].startswith("sft") else "base"
            s.append(f'<g><title>{r["name"]}: {title.lower()} {m:,.1f} ± {c:,.1f}</title>'
                     f'<line class="{cls}" x1="{sx(m - c):.1f}" x2="{sx(m + c):.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                     f'stroke-width="2" stroke-linecap="round"/>'
                     f'<circle class="{cls} ring" cx="{sx(m):.1f}" cy="{y:.1f}" r="5" stroke-width="2"/></g>')
    s.append("</svg>")
    return "\n".join(s)


def trajectories(agents: dict) -> str:
    out = []
    llms = [k for k in ("sft_main_v2", "sft_score") if k in agents]
    if not llms:
        return ""
    # Seed with the median score-SFT score (or SFT if only that exists): a typical game, not a cherry-pick.
    ref = agents[llms[-1]]["games"]
    seed = sorted(ref, key=lambda g: (g["score"], g["seed"]))[len(ref) // 2]["seed"]
    out.append(f"Sample trajectories on TEST seed {seed} (median {agents[llms[-1]]['name']} game by score). "
               "'#' = filled, '.' = empty.\n")
    for k in llms:
        g = next(x for x in agents[k]["games"] if x["seed"] == seed)
        out.append(f"=== {agents[k]['name']}: lines {g['lines_cleared']}, score {g['score']}, "
                   f"pieces {g['pieces_placed']}, game over {g['game_over']} ===")
        keys = [s for s in SNAPSHOTS if s in g["_boards"]] + ["final"]
        out.append("   ".join(f"{('after ' + str(s)) if s != 'final' else 'final':<10}" for s in keys))
        for row in zip(*(g["_boards"][s] for s in keys), strict=True):
            out.append("   ".join(f"{r:<10}" for r in row))
        out.append("")
    lost = [g for g in agents[llms[-1]]["games"] if g["game_over"]]
    if lost:
        g = lost[0]
        out.append(f"=== A lost game: {agents[llms[-1]]['name']}, seed {g['seed']}, topped out after "
                   f"{g['pieces_placed']} pieces (lines {g['lines_cleared']}, score {g['score']}) ===")
        out.extend(g["_boards"]["final"])
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("results/m5"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--decision", default="D-027", help="decisions.md entry that defines this run")
    args = ap.parse_args(argv)
    agents = load(args.dir, args.n)
    if not agents:
        raise SystemExit(f"no results in {args.dir}")
    rows, md_table = table(agents)
    comps, md_comp = comparisons(agents)
    first = next(iter(agents.values()))
    max_pieces, seeds = first["max_pieces"], [g["seed"] for g in first["games"]]
    (args.dir / "m5_summary.json").write_text(json.dumps({"agents": rows, "paired": comps}, indent=1))
    (args.dir / "m5_summary.md").write_text(
        f"# M5 final evaluation: {len(seeds)} TEST_SEEDS ({seeds[0]:,}–{seeds[-1]:,}), "
        f"{max_pieces:,} pieces ({args.decision})\n\n"
        "All games replayed from their recorded actions; replayed lines and score match every record.\n\n"
        f"{md_table}\n## Paired comparisons (same seeds)\n\n{md_comp}")
    (args.dir / "m5_results.svg").write_text(svg(rows, max_pieces))
    traj = trajectories(agents)
    if traj:
        (args.dir / "sample_trajectories.txt").write_text(traj)
    print(md_table)
    print(md_comp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

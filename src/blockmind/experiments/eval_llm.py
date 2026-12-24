"""Evaluate an LLM (optionally with a LoRA adapter) by playing games (docs/sft_spec.md section 4).

    uv run python -m blockmind.experiments.eval_llm --model Qwen/Qwen2.5-0.5B-Instruct \
        --adapter runs/sft-001 --seed-set DEV_SEEDS --n 100 --max-pieces 500 --batch-size 64 \
        --out results/m3/sft-001_dev100.json

TEST_SEEDS are reserved for the final M5 evaluation and are refused without --allow-test-seeds.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from blockmind.seeds import SEED_SETS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--adapter", default=None, help="PEFT/LoRA adapter directory")
    ap.add_argument("--base-adapter", default=None,
                    help="adapter merged into the base model first (e.g. SFT); --adapter is applied on top")
    ap.add_argument("--seed-set", default="DEV_SEEDS", choices=sorted(SEED_SETS))
    ap.add_argument("--n", type=int, default=100, help="use N seeds of the set, starting at --seed-offset")
    ap.add_argument("--seed-offset", type=int, default=0, help="index of the first seed used (default 0)")
    ap.add_argument("--max-pieces", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=64, help="games in flight (also generation batch)")
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto)")
    ap.add_argument("--dtype", default=None, help="fp16 | bf16 | fp32 (default: fp16 on cuda else fp32)")
    ap.add_argument("--merge-adapter", action="store_true", help="merge LoRA weights before decoding")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-test-seeds", action="store_true")
    ap.add_argument("--prompt-version", default="prompt-v1", help="prompt-v1 | prompt-v2 (must match training)")
    args = ap.parse_args(argv)

    if args.seed_set == "TEST_SEEDS":
        if not args.allow_test_seeds:
            print(
                "error: TEST_SEEDS are reserved for the final M5 evaluation; "
                "refusing without --allow-test-seeds.",
                file=sys.stderr,
            )
            return 2
        print("WARNING: using TEST_SEEDS, which are reserved for M5. Do not use for model selection.", file=sys.stderr)

    if args.seed_offset < 0:
        print("error: --seed-offset must be >= 0", file=sys.stderr)
        return 2
    seeds = list(SEED_SETS[args.seed_set])[args.seed_offset : args.seed_offset + args.n]
    if not seeds:
        print("error: --n must be >= 1 and --seed-offset inside the set", file=sys.stderr)
        return 2

    # Heavy imports after argument validation so refusals are instant.
    from blockmind.evaluation import evaluate_batched
    from blockmind.llm import HFPolicy

    policy = HFPolicy(
        args.model,
        adapter_path=args.adapter,
        base_adapter_path=args.base_adapter,
        device=args.device,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        merge_adapter=args.merge_adapter,
        prompt_version=args.prompt_version,
    )
    print(f"policy {policy.name} on {policy.device} ({policy.dtype}); {len(seeds)} games from {args.seed_set}")

    last = [0.0]

    def progress(done: int, total: int) -> None:
        now = time.perf_counter()
        if now - last[0] >= 10 or done == total:
            last[0] = now
            print(f"  {done}/{total} games finished", flush=True)

    report = evaluate_batched(policy, seeds, args.max_pieces, batch_size=args.batch_size, progress=progress)
    report.summary["run"] = {
        "model": args.model,
        "adapter": args.adapter,
        "base_adapter": args.base_adapter,
        "seed_set": args.seed_set,
        "n": len(seeds),
        "seed_offset": args.seed_offset,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "device": policy.device,
        "dtype": str(policy.dtype),
        "prompt_version": args.prompt_version,
    }
    report.to_json(args.out)

    s = report.summary
    print(f"wrote {args.out}")
    for k in ("lines_cleared", "score", "pieces_placed"):
        print(f"  {k}: {s[k]['mean']:.2f} +/- {s[k]['ci95']:.2f}")
    print(f"  game_over_rate={s['game_over_rate']:.3f} invalid_action_rate={s['invalid_action_rate']:.3f}")
    print(
        f"  parse_failures={s['llm']['parse_failures']}/{s['llm']['decisions']} decisions, "
        f"{s['decisions_per_second']:.1f} decisions/s, {s['wall_seconds']:.0f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

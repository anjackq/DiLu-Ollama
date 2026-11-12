"""Generate a Traffic V3 case set (reactive_v2 or stress_v3) by rejection sampling."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from multiprocessing import Pool
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dilu.traffic.generator import SUITES, GenerationError, generate_suite  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--seed", type=int, required=True, help="generator seed")
    parser.add_argument("--instances", type=int, help="instances per template (spec: reactive 10, stress 8)")
    parser.add_argument("--traffic-seeds", type=int, default=3)
    parser.add_argument("--budget", type=int, default=50, help="max sampled instances per template")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, required=True, help="cases.json to write")
    parser.add_argument("--cache-dir", type=Path, help="per-template resume cache (default: <out dir>/.generation_cache)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    instances = args.instances or (10 if args.suite == "reactive_v2" else 8)
    cache_dir = args.cache_dir or args.out.parent / ".generation_cache"
    started = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Pool(args.processes) as pool:
            suite = generate_suite(
                args.suite, generator_seed=args.seed, instances=instances, traffic_seeds=args.traffic_seeds,
                budget=args.budget, map_fn=lambda fn, jobs: pool.imap(fn, jobs, chunksize=1), cache_dir=cache_dir,
            )
    except GenerationError as err:
        failed = args.out.with_name("generation_failed.json")
        failed.write_text(json.dumps({"error": str(err), "acceptance": err.acceptance}, indent=2), encoding="utf-8")
        _print_table(err.acceptance)
        print(f"FAILED: {err} (all rates -> {failed})")
        return 2
    suite["generator"]["elapsed_s"] = round(time.time() - started, 1)
    args.out.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    _print_table(suite["generator"]["acceptance"])
    print(f"{len(suite['cases'])} cases, {suite['generator']['elapsed_s']} s -> {args.out}")
    return 0


def _print_table(acceptance: dict) -> None:
    print("| template | accepted | attempts | rate | reasons |")
    print("|---|---|---|---|---|")
    for name, meta in acceptance.items():
        print(f"| {name} | {meta['accepted']} | {meta['attempts']} | {meta['rate']:.2f} | {meta['reasons']} |")


if __name__ == "__main__":
    raise SystemExit(main())

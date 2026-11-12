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

from dilu.traffic.generator import SUITES, generate_suite  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--seed", type=int, required=True, help="generator seed")
    parser.add_argument("--instances", type=int, help="instances per template (spec: reactive 10, stress 8)")
    parser.add_argument("--traffic-seeds", type=int, default=3)
    parser.add_argument("--budget", type=int, default=50, help="max sampled instances per template")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, required=True, help="cases.json to write")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    instances = args.instances or (10 if args.suite == "reactive_v2" else 8)
    started = time.time()
    with Pool(args.processes) as pool:
        suite = generate_suite(
            args.suite, generator_seed=args.seed, instances=instances, traffic_seeds=args.traffic_seeds,
            budget=args.budget, map_fn=pool.map,
        )
    suite["generator"]["elapsed_s"] = round(time.time() - started, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    print("| template | accepted | attempts | rate | reasons |")
    print("|---|---|---|---|---|")
    for name, meta in suite["generator"]["acceptance"].items():
        print(f"| {name} | {meta['accepted']} | {meta['attempts']} | {meta['rate']:.2f} | {meta['reasons']} |")
    print(f"{len(suite['cases'])} cases, {suite['generator']['elapsed_s']} s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

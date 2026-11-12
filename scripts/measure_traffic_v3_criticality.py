"""Phase 0a: measure how often decisions matter in Traffic V3 background traffic."""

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

from dilu.traffic.criticality_report import BANDS, POLICIES, band_density, run_job, summarize_labels  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, default=Path("results/traffic_v3_phase0a"))
    parser.add_argument("--densities", type=float, nargs="*", help="ad-hoc densities (veh/km/lane) instead of the bands")
    parser.add_argument("--policies", nargs="*", choices=POLICIES, default=list(POLICIES))
    return parser


def _fmt(value: object) -> str:
    return "-" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bands = [f"d{d:g}" for d in args.densities] if args.densities else list(BANDS)
    policies = list(args.policies)
    jobs = [(band, seed, policy) for band in bands for seed in range(1, args.seeds + 1) for policy in policies]
    started = time.time()
    with Pool(args.processes) as pool:
        results = pool.map(run_job, jobs, chunksize=1)
    cells = []
    for band in bands:
        for policy in policies:
            cell = [r for r in results if r["band"] == band and r["policy"] == policy]
            labels = [label for r in cell for label in r["labels"]]
            chosen = [action for r in cell for action in r["chosen"]]
            cells.append(
                {
                    "band": band,
                    "density_veh_per_km_per_lane": band_density(band),
                    "policy": policy,
                    "episodes": len(cell),
                    "crash_rate": sum(r["crashed"] for r in cell) / len(cell),
                    "mean_steps": sum(r["steps"] for r in cell) / len(cell),
                    "summary": summarize_labels(labels, chosen),
                }
            )
    report = {"seeds": args.seeds, "jobs": len(jobs), "elapsed_s": round(time.time() - started, 1), "cells": cells}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print(f"| band | policy | episodes | crash | decisions | critical/min (delta=20) | idle-suboptimal | "
          f"safe on safety-crit | correct deviation | mean regret |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        s, d20 = c["summary"], c["summary"]["by_delta"][20.0]
        print(
            f"| {c['band']} | {c['policy']} | {c['episodes']} | {_fmt(c['crash_rate'])} | {s['n_decisions']} | "
            f"{_fmt(d20['critical_per_min'])} | {_fmt(d20['idle_suboptimal_share'])} | "
            f"{_fmt(s['safe_action_rate_on_safety_critical'])} | {_fmt(s['correct_deviation_rate_on_idle_suboptimal'])} | "
            f"{_fmt(s['mean_regret'])} |"
        )
    print(f"elapsed {report['elapsed_s']} s -> {args.out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

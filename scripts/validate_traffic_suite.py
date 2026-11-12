"""Run the reference policies over a generated Traffic V3 suite and write its gate report (G1-G8)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dilu.traffic.suite_episodes import EpisodeRecord, run_episode  # noqa: E402
from dilu.traffic.validation import CONSTANT_BASELINES, gate_report, run_gates  # noqa: E402

UNSHIELDED = ("oracle", "idm_mobil", "idle")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True, help="cases.json of a generated suite")
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    return parser


def _job(job: tuple[dict[str, Any], str, bool]) -> EpisodeRecord:
    case, policy, shield = job
    return run_episode(case, policy, shield=shield)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    case_set = json.loads(args.suite.read_text(encoding="utf-8"))
    jobs = [(c, p, False) for c in case_set["cases"] for p in UNSHIELDED]
    jobs += [(c, p, True) for c in case_set["cases"] for p in CONSTANT_BASELINES]
    jobs.sort(key=lambda j: j[1] != "oracle")  # the slow labelled episodes first
    started = time.time()
    with Pool(args.processes) as pool:
        results = pool.map(_job, jobs, chunksize=1)
    records: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for record in results:
        records[record.policy].append(record)
    gates = run_gates(case_set, records)
    report = gate_report(case_set, gates)
    report["elapsed_s"] = round(time.time() - started, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "gate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(asdict(record)) + "\n")
    print("| gate | passed | value | threshold | detail |")
    print("|---|---|---|---|---|")
    for g in gates:
        value = "-" if g.value is None else f"{g.value:.3f}"
        print(f"| {g.gate} | {g.passed} | {value} | {g.threshold} | {g.detail} |")
    print(f"suite passed: {report['passed']}  ({len(results)} episodes, {report['elapsed_s']} s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

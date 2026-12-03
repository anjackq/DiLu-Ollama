"""Build an auditable Stress V2 harness-ablation case set.

The default paper ablation uses the first three deterministic cases from each
Stress V2 category. Step 11 also uses this script to materialize the full
120-case Stress V2 surface by selecting all 12 cases from each category.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dilu.runtime.task_benchmark import load_benchmark_case_set


CATEGORIES = (
    "mandatory_overtake_slow_lead",
    "timed_gap_overtake",
    "traffic_jam_escape",
    "traffic_jam_patience",
    "multi_lane_route_discipline",
    "bottleneck_merge_pressure",
    "cut_in_then_recover",
    "false_opening_stability",
    "dense_four_lane_flow",
    "stop_go_wave_response",
)


def _default_benchmark_name(cases_per_category: int) -> str:
    total_cases = len(CATEGORIES) * cases_per_category
    if total_cases == 120:
        return "dilu_highway_reactive_stress_v2_harness_ablation_full120"
    return f"dilu_highway_reactive_stress_v2_harness_ablation_{total_cases}"


def _default_description(cases_per_category: int) -> str:
    total_cases = len(CATEGORIES) * cases_per_category
    if total_cases == 120:
        return (
            "Full DiLu-Ollama runtime-harness ablation surface: all 12 "
            "deterministic cases from each Stress V2 category."
        )
    return (
        "DiLu-Ollama runtime-harness ablation subset: first "
        f"{cases_per_category} deterministic cases from each Stress V2 category."
    )


def select_cases(source_name: str, cases_per_category: int) -> dict[str, Any]:
    source = load_benchmark_case_set(source_name)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in source["cases"]:
        category = str(case.get("category") or "")
        if category in CATEGORIES:
            grouped[category].append(case)

    missing = [category for category in CATEGORIES if len(grouped[category]) < cases_per_category]
    if missing:
        raise ValueError(f"Missing enough cases for categories: {missing}")

    selected: list[dict[str, Any]] = []
    for category in CATEGORIES:
        selected.extend(grouped[category][:cases_per_category])

    return {
        "benchmark_name": _default_benchmark_name(cases_per_category),
        "version": "1.0",
        "description": _default_description(cases_per_category),
        "target_env_id": source["target_env_id"],
        "scenario_family": source["scenario_family"],
        "defaults": source["defaults"],
        "categories": list(CATEGORIES),
        "source_benchmark_name": source["benchmark_name"],
        "source_case_set_path": source["case_set_path"],
        "cases_per_category": int(cases_per_category),
        "total_cases": len(selected),
        "cases": selected,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="dilu_highway_reactive_stress_v2")
    parser.add_argument("--cases-per-category", type=int, default=3)
    parser.add_argument(
        "--output",
        default="results/analysis/stress_v2_harness_ablation_20260624/cases_30.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cases_per_category <= 0:
        raise ValueError("--cases-per-category must be positive.")
    case_set = select_cases(args.source, args.cases_per_category)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(case_set, indent=2), encoding="utf-8")
    print(f"Wrote {len(case_set['cases'])} cases to {output_path}")


if __name__ == "__main__":
    main()

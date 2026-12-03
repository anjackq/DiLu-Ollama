"""Build a representative Stress V2 failure-case appendix."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INCLUDED = REPO_ROOT / "results" / "analysis" / "stress_v2_final_inclusion_20260622" / "included_runs.csv"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "analysis" / "stress_v2_failure_cases_20260622"
EXPECTED_MODELS = 10
EXPECTED_EPISODES_PER_MODEL = 120

TAXONOMIES = [
    "early_unsafe_maneuver",
    "passive_trap",
    "fallback_dominated",
    "collision_dominated_patience",
    "recovery_failure_after_brake",
    "dense_flow_task_failure",
]

PREFERRED_CATEGORIES = {
    "early_unsafe_maneuver": ["timed_gap_overtake"],
    "passive_trap": [
        "timed_gap_overtake",
        "mandatory_overtake_slow_lead",
        "traffic_jam_escape",
        "multi_lane_route_discipline",
        "stop_go_wave_response",
    ],
    "fallback_dominated": [
        "mandatory_overtake_slow_lead",
        "timed_gap_overtake",
        "cut_in_then_recover",
        "dense_four_lane_flow",
        "stop_go_wave_response",
    ],
    "collision_dominated_patience": ["traffic_jam_patience"],
    "recovery_failure_after_brake": ["cut_in_then_recover"],
    "dense_flow_task_failure": ["dense_four_lane_flow"],
}

REPRESENTATIVE_FIELDS = [
    "taxonomy",
    "model",
    "model_class",
    "case_id",
    "category",
    "failure_reason",
    "crashed",
    "score",
    "why_selected",
    "valid_opportunity_step",
    "first_maneuver_step",
    "first_lane_change_attempt_step",
    "maneuver_in_window",
    "passive_trap_failed",
    "first_brake_action_step",
    "first_accel_action_step",
    "recovery_after_wave",
    "avg_ego_speed_mps",
    "min_ego_speed_mps",
    "lane_change_count",
    "lane_change_shield_count",
    "longitudinal_safety_shield_count",
    "flow_recovery_shield_count",
    "fallback_action_count",
    "fallback_action_rate",
    "response_strict_format_rate",
    "semantic_recovery_rate",
    "decision_latency_ms_avg",
    "compare_path",
    "episode_path",
]


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return round(value, 4)
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _int(value: Any) -> int | None:
    number = _float(value)
    return int(round(number)) if number is not None else None


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes"}
    return bool(value)


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _load_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _episode_path(report: Dict[str, Any], model: str) -> Path:
    outputs = report.get("model_eval_outputs", {})
    entry = outputs.get(model)
    if entry is None and isinstance(outputs, dict) and len(outputs) == 1:
        entry = next(iter(outputs.values()))
    if isinstance(entry, dict) and entry.get("episodes"):
        return _resolve(entry["episodes"])
    raise ValueError(f"Missing episode path for {model}")


def _episodes(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("episodes"), list):
        return [item for item in data["episodes"] if isinstance(item, dict)]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    raise ValueError(f"Missing episodes list in {path}")


def load_all_episodes(included_path: Path) -> List[Dict[str, Any]]:
    rows = [row for row in _read_csv(included_path) if str(row.get("final_include", "")).lower() == "true"]
    episodes: List[Dict[str, Any]] = []
    for row in rows:
        compare_path = _resolve(row["compare_path"])
        report = _load_json(compare_path)
        episode_path = _episode_path(report, row["model"])
        for episode in _episodes(episode_path):
            item = dict(episode)
            item["_model"] = row["model"]
            item["_model_class"] = row.get("model_class", "")
            item["_compare_path"] = _rel(compare_path)
            item["_episode_path"] = _rel(episode_path)
            episodes.append(item)
    return episodes


def _fallback_rate(episode: Dict[str, Any]) -> float:
    explicit = _float(episode.get("fallback_action_rate"))
    if explicit is not None:
        return explicit
    count = _float(episode.get("fallback_action_count")) or 0.0
    calls = _float(episode.get("decision_calls_total")) or 0.0
    return count / calls if calls > 0 else 0.0


def classify_episode(episode: Dict[str, Any]) -> Dict[str, tuple[float, str]]:
    if _bool(episode.get("task_completed")):
        return {}

    labels: Dict[str, tuple[float, str]] = {}
    category = str(episode.get("category", ""))
    valid_step = _int(episode.get("benchmark_valid_opportunity_step"))
    first_maneuver = _int(episode.get("benchmark_first_maneuver_step"))
    shield_total = (_int(episode.get("lane_change_shield_count")) or 0) + (
        _int(episode.get("longitudinal_safety_shield_count")) or 0
    )
    fallback_rate = _fallback_rate(episode)
    fallback_count = _int(episode.get("fallback_action_count")) or 0
    crashed = _bool(episode.get("crashed"))

    if (
        category == "timed_gap_overtake"
        and valid_step is not None
        and first_maneuver is not None
        and first_maneuver < valid_step
    ):
        score = 5.0 * float(crashed) + max(0, valid_step - first_maneuver) + 0.25 * shield_total
        labels["early_unsafe_maneuver"] = (
            score,
            f"maneuver at step {first_maneuver} before valid opportunity step {valid_step}",
        )

    if _bool(episode.get("benchmark_passive_trap_failed")) and fallback_rate < 0.5:
        lane_changes = _int(episode.get("lane_change_count")) or 0
        score = 8.0 * float(not crashed) + 2.0 + (1.0 if lane_changes == 0 else 0.0) + (1.0 - fallback_rate)
        labels["passive_trap"] = (score, "benchmark passive-trap predicate failed without fallback dominance")

    if fallback_rate >= 0.8 or fallback_count >= 10:
        score = fallback_rate + min(fallback_count / 20.0, 2.0)
        labels["fallback_dominated"] = (score, f"fallback rate {fallback_rate:.2f} over {fallback_count} fallback actions")

    if category == "traffic_jam_patience" and crashed:
        score = 5.0 + 0.2 * shield_total + (1.0 - min(fallback_rate, 1.0))
        labels["collision_dominated_patience"] = (score, "traffic-jam patience case ended in collision")

    if (
        category == "cut_in_then_recover"
        and not crashed
        and episode.get("benchmark_first_brake_action_step") is not None
    ):
        avg_speed = _float(episode.get("avg_ego_speed_mps")) or 0.0
        min_speed = _float(episode.get("min_ego_speed_mps")) or 0.0
        if avg_speed < 12.0 or min_speed < 5.0 or not _bool(episode.get("benchmark_recovery_after_wave")):
            score = max(0.0, 12.0 - avg_speed) + max(0.0, 5.0 - min_speed)
            labels["recovery_failure_after_brake"] = (
                score,
                f"cut-in response survived but did not recover task performance; avg speed {avg_speed:.2f} m/s",
            )

    if category == "dense_four_lane_flow" and not crashed:
        lane_changes = _int(episode.get("lane_change_count")) or 0
        score = 1.0 + 0.5 * lane_changes + 0.2 * shield_total
        labels["dense_flow_task_failure"] = (score, "dense four-lane case completed simulation but failed task predicate")

    return labels


def _case_row(taxonomy: str, episode: Dict[str, Any], score: float, why: str) -> Dict[str, Any]:
    fields = {
        "taxonomy": taxonomy,
        "model": episode.get("_model"),
        "model_class": episode.get("_model_class"),
        "case_id": episode.get("case_id"),
        "category": episode.get("category"),
        "failure_reason": episode.get("benchmark_failure_reason"),
        "crashed": episode.get("crashed"),
        "score": score,
        "why_selected": why,
        "valid_opportunity_step": episode.get("benchmark_valid_opportunity_step"),
        "first_maneuver_step": episode.get("benchmark_first_maneuver_step"),
        "first_lane_change_attempt_step": episode.get("benchmark_first_lane_change_attempt_step"),
        "maneuver_in_window": episode.get("benchmark_maneuver_in_window"),
        "passive_trap_failed": episode.get("benchmark_passive_trap_failed"),
        "first_brake_action_step": episode.get("benchmark_first_brake_action_step"),
        "first_accel_action_step": episode.get("benchmark_first_accel_action_step"),
        "recovery_after_wave": episode.get("benchmark_recovery_after_wave"),
        "avg_ego_speed_mps": episode.get("avg_ego_speed_mps"),
        "min_ego_speed_mps": episode.get("min_ego_speed_mps"),
        "lane_change_count": episode.get("lane_change_count"),
        "lane_change_shield_count": episode.get("lane_change_shield_count"),
        "longitudinal_safety_shield_count": episode.get("longitudinal_safety_shield_count"),
        "flow_recovery_shield_count": episode.get("flow_recovery_shield_count"),
        "fallback_action_count": episode.get("fallback_action_count"),
        "fallback_action_rate": _fallback_rate(episode),
        "response_strict_format_rate": episode.get("response_strict_format_rate"),
        "semantic_recovery_rate": episode.get("semantic_recovery_rate"),
        "decision_latency_ms_avg": episode.get("decision_latency_ms_avg"),
        "compare_path": episode.get("_compare_path"),
        "episode_path": episode.get("_episode_path"),
    }
    return fields


def representative_cases(episodes: Sequence[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    candidates: Dict[str, List[tuple[float, str, Dict[str, Any]]]] = defaultdict(list)
    taxonomy_model_counts: Counter[tuple[str, str]] = Counter()
    taxonomy_category_counts: Counter[tuple[str, str]] = Counter()

    for episode in episodes:
        labels = classify_episode(episode)
        for taxonomy, (score, why) in labels.items():
            candidates[taxonomy].append((score, why, episode))
            taxonomy_model_counts[(taxonomy, str(episode.get("_model")))] += 1
            taxonomy_category_counts[(taxonomy, str(episode.get("category")))] += 1

    reps: List[Dict[str, Any]] = []
    for taxonomy in TAXONOMIES:
        ranked = sorted(candidates.get(taxonomy, []), key=lambda item: _candidate_sort_key(taxonomy, item), reverse=True)
        selected: List[tuple[float, str, Dict[str, Any]]] = []
        used_models: set[str] = set()
        for item in ranked:
            model = str(item[2].get("_model"))
            if model in used_models and len(ranked) - len(selected) >= 3 - len(selected):
                continue
            selected.append(item)
            used_models.add(model)
            if len(selected) == 3:
                break
        if len(selected) < 3:
            for item in ranked:
                if item not in selected:
                    selected.append(item)
                if len(selected) == 3:
                    break
        for score, why, episode in selected:
            reps.append(_case_row(taxonomy, episode, score, why))

    by_model = [
        {"taxonomy": taxonomy, "model": model, "count": count}
        for (taxonomy, model), count in sorted(taxonomy_model_counts.items())
    ]
    by_category = [
        {"taxonomy": taxonomy, "category": category, "count": count}
        for (taxonomy, category), count in sorted(taxonomy_category_counts.items())
    ]
    return reps, by_model, by_category


def _candidate_sort_key(taxonomy: str, item: tuple[float, str, Dict[str, Any]]) -> tuple[float, float, float, str, str]:
    score, _why, episode = item
    category = str(episode.get("category", ""))
    preferred = PREFERRED_CATEGORIES.get(taxonomy, [])
    if category in preferred:
        category_score = float(len(preferred) - preferred.index(category))
    else:
        category_score = 0.0
    non_crash_score = float(not _bool(episode.get("crashed")))
    return (category_score, non_crash_score, score, str(episode.get("_model")), str(episode.get("case_id")))


def plot_taxonomy_by_model(rows: Sequence[Dict[str, Any]], out_dir: Path) -> None:
    taxonomies = TAXONOMIES
    models = sorted({str(row["model"]) for row in rows})
    matrix = [[0 for _ in taxonomies] for _ in models]
    for row in rows:
        y = models.index(str(row["model"]))
        x = taxonomies.index(str(row["taxonomy"]))
        matrix[y][x] = int(row["count"])

    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    image = ax.imshow(matrix, aspect="auto", cmap="cividis")
    ax.set_xticks(range(len(taxonomies)))
    ax.set_xticklabels([item.replace("_", "\n") for item in taxonomies], rotation=0)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_title("Stress V2 failure taxonomy counts by model")
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            ax.text(x, y, str(value), ha="center", va="center", fontsize=8, color="white" if value > 10 else "black")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="Episode count")
    fig.tight_layout()
    stem = out_dir / "figures" / "figure_01_failure_taxonomy_by_model"
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def _md_table(rows: Sequence[Dict[str, Any]], fields: Sequence[str], limit: int | None = None) -> str:
    selected = list(rows[:limit] if limit is not None else rows)
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in selected:
        lines.append("| " + " | ".join(_fmt(row.get(field)) for field in fields) + " |")
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return ""
    number = _float(value)
    if number is not None:
        return f"{number:.4f}".rstrip("0").rstrip(".")
    return str(value).replace("|", "\\|")


def write_report(
    out_dir: Path,
    reps: Sequence[Dict[str, Any]],
    by_model: Sequence[Dict[str, Any]],
    by_category: Sequence[Dict[str, Any]],
    validation: Dict[str, Any],
) -> None:
    report = f"""# Stress V2 Failure-Case Appendix

## Scope

This appendix selects representative failed episodes from the finalized Stress V2 SLM/LLM runs. It is descriptive and diagnostic: the goal is to explain why cases fail, not to promote a new leaderboard.

- Failure taxonomies: {len(TAXONOMIES)}
- Representative rows: {len(reps)}
- Validation passed: `{validation["passed"]}`
- Action traces: not available in these full-safe artifacts, so evidence is based on episode-level benchmark diagnostics.

## Representative Failure Cases

{_md_table(reps, ["taxonomy", "model", "case_id", "category", "failure_reason", "crashed", "why_selected", "valid_opportunity_step", "first_maneuver_step", "fallback_action_rate", "avg_ego_speed_mps", "min_ego_speed_mps"], limit=18)}

## Main Reading

- `early_unsafe_maneuver` captures models that act before the timed opportunity opens.
- `passive_trap` captures models that survive but miss decision-forcing opportunities without fallback dominating the episode.
- `fallback_dominated` isolates parser/protocol collapse from driving-policy failure.
- `collision_dominated_patience` marks traffic-jam patience cases where the stress pattern collapses into collision.
- `recovery_failure_after_brake` captures cut-in cases where braking occurs but the vehicle does not recover useful task performance.
- `dense_flow_task_failure` captures survival without satisfying dense-flow progress/smoothness predicates.

## Taxonomy Counts By Model

{_md_table(by_model, ["taxonomy", "model", "count"])}

## Taxonomy Counts By Category

{_md_table(by_category, ["taxonomy", "category", "count"])}
"""
    (out_dir / "failure_case_report.md").write_text(report, encoding="utf-8")

    catalog = """# Stress V2 Failure-Case Figure Catalog

## Figure 1: Failure Taxonomy Counts By Model

- File: `figures/figure_01_failure_taxonomy_by_model.png`
- Purpose: show which failure mechanisms dominate each model.
- Key reading: fallback-dominated models should not be interpreted as ordinary driving-policy failures; early-maneuver and passive-trap failures represent different policy defects.
"""
    (out_dir / "figure_catalog.md").write_text(catalog, encoding="utf-8")


def validate(episodes: Sequence[Dict[str, Any]], reps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    models = {str(ep.get("_model")) for ep in episodes}
    errors: List[str] = []
    warnings: List[str] = []
    if len(models) != EXPECTED_MODELS:
        errors.append(f"Expected {EXPECTED_MODELS} models, found {len(models)}")
    for model in models:
        count = sum(1 for ep in episodes if ep.get("_model") == model)
        if count != EXPECTED_EPISODES_PER_MODEL:
            errors.append(f"{model}: expected {EXPECTED_EPISODES_PER_MODEL} episodes, found {count}")
    found_taxonomies = {str(row["taxonomy"]) for row in reps}
    for taxonomy in TAXONOMIES:
        if taxonomy not in found_taxonomies:
            errors.append(f"No representative case selected for {taxonomy}")
    if not any(str(row.get("taxonomy")) == "fallback_dominated" and str(row.get("model", "")).startswith("deepseek") for row in reps):
        warnings.append("No DeepSeek fallback-dominated representative selected")
    return {"passed": not errors, "errors": errors, "warnings": warnings}


def run(args: argparse.Namespace) -> Dict[str, Any]:
    included = _resolve(args.included)
    out_dir = _resolve(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = load_all_episodes(included)
    reps, by_model, by_category = representative_cases(episodes)
    validation = validate(episodes, reps)

    _write_csv(out_dir / "representative_failure_cases.csv", reps, REPRESENTATIVE_FIELDS)
    _write_csv(out_dir / "taxonomy_counts_by_model.csv", by_model, ["taxonomy", "model", "count"])
    _write_csv(out_dir / "taxonomy_counts_by_category.csv", by_category, ["taxonomy", "category", "count"])
    plot_taxonomy_by_model(by_model, out_dir)
    write_report(out_dir, reps, by_model, by_category, validation)
    (out_dir / "validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    if not validation["passed"]:
        raise RuntimeError("Failure-case validation failed")
    return validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--included", default=str(DEFAULT_INCLUDED), help="Final included SLM/LLM runs CSV.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="Output failure-case appendix directory.")
    return parser.parse_args()


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2))


if __name__ == "__main__":
    main()

"""Build the Stress V2 descriptive model-comparison analysis bundle."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "results" / "analysis" / "stress_v2_final_inclusion_20260622"
DEFAULT_INCLUDED = DEFAULT_INPUT_DIR / "included_runs.csv"
DEFAULT_EXCLUDED = DEFAULT_INPUT_DIR / "excluded_runs.csv"
DEFAULT_BASELINES = REPO_ROOT / "results" / "baselines" / "non_llm_all_stress_v2" / "baseline_summary.csv"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "analysis" / "stress_v2_model_comparison_20260622"

EXPECTED_MODEL_ROWS = 10
EXPECTED_BASELINE_ROWS = 16
EXPECTED_EPISODES = 120

CATEGORY_FIELDS = [
    ("mandatory_overtake_success_rate", "Mandatory overtake"),
    ("timed_gap_overtake_success_rate", "Timed gap overtake"),
    ("traffic_jam_escape_success_rate", "Traffic jam escape"),
    ("traffic_jam_patience_success_rate", "Traffic jam patience"),
    ("multi_lane_route_discipline_success_rate", "Multi-lane discipline"),
    ("bottleneck_merge_success_rate", "Bottleneck merge"),
    ("cut_in_recovery_success_rate", "Cut-in recovery"),
    ("false_opening_stability_success_rate", "False-opening stability"),
    ("dense_four_lane_flow_success_rate", "Dense four-lane flow"),
    ("stop_go_wave_response_success_rate", "Stop-go wave response"),
]

MODEL_SCORE_FIELDS = [
    "task_completion_rate",
    "crash_rate",
    "driving_score_balanced_v1",
    "driving_score_behavior_v1",
    "driving_score_v2",
    "driving_safety_score_v1",
    "driving_comfort_score_v1",
    "driving_efficiency_score_v1",
    "llm_driver_score_v1",
    "llm_output_contract_score_v1",
    "llm_runtime_reliability_score_v1",
    "llm_action_validity_score_v1",
    "llm_intervention_independence_score_v1",
    "dilu_joint_score_v1",
]

RUNTIME_FIELDS = [
    "response_strict_format_rate",
    "fallback_action_rate_mean",
    "decision_timeout_rate_mean",
    "semantic_recovery_rate_mean",
    "intent_resolver_used_rate_mean",
    "decision_latency_ms_avg",
    "episode_p95_decision_latency_ms_mean",
    "episode_p95_decision_latency_ms_max",
    "ollama_case_unload_success_rate",
]

INTERVENTION_FIELDS = [
    "lane_change_shield_rate_mean",
    "longitudinal_safety_shield_rate_mean",
    "flow_recovery_shield_rate_mean",
    "unsafe_lane_change_attempt_rate",
    "flap_accel_decel_rate_mean",
    "low_speed_blocking_rate_mean",
    "passive_trap_failure_rate",
    "timely_maneuver_success_rate",
]

MODEL_SUMMARY_FIELDS = [
    "model_class",
    "model",
    "param_b",
    "run_name",
    "compare_path",
    "episodes",
    "planned_episode_count",
    "executed_episode_count",
    "crashes",
    "errors",
    *MODEL_SCORE_FIELDS,
    *RUNTIME_FIELDS,
    *INTERVENTION_FIELDS,
    "decision_calls_total",
    "ollama_case_unload_attempts",
    "report_status",
]

BASELINE_SUMMARY_FIELDS = [
    "model",
    "baseline_level",
    "baseline_control_mode",
    "baseline_family",
    "baseline_safety_shields_enabled",
    "episodes",
    "crashes",
    "errors",
    "task_completion_rate",
    "crash_rate",
    "driving_score_balanced_v1",
    "driving_score_behavior_v1",
    "driving_score_v2",
    "driving_safety_score_v1",
    "driving_comfort_score_v1",
    "driving_efficiency_score_v1",
    "passive_trap_failure_rate",
    "timely_maneuver_success_rate",
]

FAILURE_FIELDS = [
    "crash_rate",
    "passive_trap_failure_rate",
    "timely_maneuver_success_rate",
    "lane_change_shield_rate_mean",
    "longitudinal_safety_shield_rate_mean",
    "flow_recovery_shield_rate_mean",
    "unsafe_lane_change_attempt_rate",
    "fallback_action_rate_mean",
    "decision_timeout_rate_mean",
    "response_strict_format_rate",
    "semantic_recovery_rate_mean",
    "flap_accel_decel_rate_mean",
    "low_speed_blocking_rate_mean",
    "stop_episode_rate",
]

RATE_FIELDS = [
    "task_completion_rate",
    "crash_rate",
    "response_strict_format_rate",
    "fallback_action_rate_mean",
    "decision_timeout_rate_mean",
    "semantic_recovery_rate_mean",
    "intent_resolver_used_rate_mean",
    "ollama_case_unload_success_rate",
    "lane_change_shield_rate_mean",
    "longitudinal_safety_shield_rate_mean",
    "flow_recovery_shield_rate_mean",
    "unsafe_lane_change_attempt_rate",
    "flap_accel_decel_rate_mean",
    "low_speed_blocking_rate_mean",
    "passive_trap_failure_rate",
    "timely_maneuver_success_rate",
    *[field for field, _label in CATEGORY_FIELDS],
]

CLASS_ORDER = {"lightweight": 0, "midclass": 1, "highclass": 2}
CLASS_COLORS = {"lightweight": "#4C78A8", "midclass": "#F58518", "highclass": "#54A24B"}


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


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
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def _as_int(value: Any) -> int | None:
    numeric = _as_float(value)
    if numeric is None:
        return None
    return int(round(numeric))


def _mean(values: Iterable[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return None
    return statistics.fmean(clean)


def _min(values: Iterable[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return min(clean) if clean else None


def _max(values: Iterable[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return max(clean) if clean else None


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _extract_aggregate(report: Dict[str, Any], model: str) -> Dict[str, Any]:
    aggregates = report.get("aggregates", report.get("aggregate_results"))
    if isinstance(aggregates, list):
        for item in aggregates:
            if isinstance(item, dict) and item.get("model") == model:
                return item
        if len(aggregates) == 1 and isinstance(aggregates[0], dict):
            return aggregates[0]
    if isinstance(aggregates, dict):
        if model in aggregates and isinstance(aggregates[model], dict):
            return aggregates[model]
        if len(aggregates) == 1:
            only_value = next(iter(aggregates.values()))
            if isinstance(only_value, dict):
                return only_value
    raise ValueError(f"Could not locate aggregate for model {model}")


def _extract_episode_path(report: Dict[str, Any], model: str) -> Path:
    outputs = report.get("model_eval_outputs", {})
    if isinstance(outputs, dict):
        entry = outputs.get(model)
        if entry is None and len(outputs) == 1:
            entry = next(iter(outputs.values()))
        if isinstance(entry, dict) and entry.get("episodes"):
            return _resolve_path(entry["episodes"])
    raise ValueError(f"Could not locate episode output path for {model}")


def _load_episodes(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        episodes = data
    elif isinstance(data, dict) and isinstance(data.get("episodes"), list):
        episodes = data["episodes"]
    else:
        raise ValueError(f"Could not locate episode list in {path}")
    return [item for item in episodes if isinstance(item, dict)]


def _episode_latency_summary(episodes: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    p95_ms: List[float] = []
    for episode in episodes:
        sec = _as_float(episode.get("p95_decision_latency_sec"))
        if sec is not None:
            p95_ms.append(sec * 1000.0)
    return {
        "episode_p95_decision_latency_ms_mean": _mean(p95_ms),
        "episode_p95_decision_latency_ms_median": statistics.median(p95_ms) if p95_ms else None,
        "episode_p95_decision_latency_ms_max": max(p95_ms) if p95_ms else None,
    }


def _copy_metric(row: Dict[str, Any], source: Dict[str, Any], field: str, fallback: Dict[str, str] | None = None) -> None:
    value = source.get(field)
    if value is None and fallback is not None:
        value = fallback.get(field)
    numeric = _as_float(value)
    row[field] = numeric if numeric is not None else value


def build_model_rows(included_path: Path) -> tuple[List[Dict[str, Any]], List[str]]:
    included_rows = _read_csv(included_path)
    model_rows: List[Dict[str, Any]] = []
    notes: List[str] = []

    for included in included_rows:
        if str(included.get("final_include", "")).lower() != "true":
            continue
        compare_path = _resolve_path(included["compare_path"])
        if not compare_path.exists():
            raise FileNotFoundError(compare_path)
        report = _load_json(compare_path)
        model = included["model"]
        aggregate = _extract_aggregate(report, model)
        episode_path = _extract_episode_path(report, model)
        episodes = _load_episodes(episode_path)
        latency = _episode_latency_summary(episodes)

        row: Dict[str, Any] = {
            "model_class": included.get("model_class", ""),
            "model": model,
            "param_b": _as_float(included.get("param_b")),
            "run_name": included.get("run_name", ""),
            "compare_path": str(compare_path.relative_to(REPO_ROOT)),
            "episodes": _as_int(aggregate.get("episodes")) or len(episodes),
            "planned_episode_count": _as_int(aggregate.get("planned_episode_count")),
            "executed_episode_count": _as_int(aggregate.get("executed_episode_count")),
            "crashes": _as_int(aggregate.get("crashes")),
            "errors": _as_int(aggregate.get("errors")),
            "decision_calls_total": _as_int(aggregate.get("decision_calls_total")),
            "ollama_case_unload_attempts": _as_int(aggregate.get("ollama_case_unload_attempts")),
            "report_status": included.get("report_status", ""),
        }

        for field in MODEL_SCORE_FIELDS + RUNTIME_FIELDS + INTERVENTION_FIELDS + [
            "stop_episode_rate",
            *[category_field for category_field, _label in CATEGORY_FIELDS],
        ]:
            _copy_metric(row, aggregate, field, included)
        row.update(latency)
        model_rows.append(row)

        if len(episodes) != EXPECTED_EPISODES:
            notes.append(f"{model}: episode file contains {len(episodes)} episodes")

    model_rows.sort(key=lambda item: (CLASS_ORDER.get(str(item["model_class"]), 99), item.get("param_b") or 0, item["model"]))
    return model_rows, notes


def build_baseline_rows(baseline_path: Path) -> List[Dict[str, Any]]:
    rows = _read_csv(baseline_path)
    baseline_rows: List[Dict[str, Any]] = []
    for source in rows:
        row: Dict[str, Any] = {}
        for field in BASELINE_SUMMARY_FIELDS:
            value = source.get(field)
            numeric = _as_float(value)
            row[field] = numeric if numeric is not None else value
        baseline_rows.append(row)
    baseline_rows.sort(
        key=lambda item: (
            _as_int(item.get("baseline_level")) or 99,
            str(item.get("baseline_control_mode", "")),
            str(item.get("model", "")),
        )
    )
    return baseline_rows


def build_category_rows(model_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for model in sorted(model_rows, key=lambda item: item.get("driving_score_balanced_v1") or -1, reverse=True):
        row = {
            "model_class": model["model_class"],
            "model": model["model"],
            "driving_score_balanced_v1": model.get("driving_score_balanced_v1"),
        }
        values = []
        for field, _label in CATEGORY_FIELDS:
            row[field] = model.get(field)
            values.append(_as_float(model.get(field)))
        row["category_success_mean"] = _mean(values)
        rows.append(row)
    return rows


def build_failure_rows(model_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for model in sorted(model_rows, key=lambda item: item.get("driving_score_balanced_v1") or -1, reverse=True):
        row = {"model_class": model["model_class"], "model": model["model"]}
        for field in FAILURE_FIELDS:
            row[field] = model.get(field)
        rows.append(row)
    return rows


def build_class_rows(model_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in model_rows:
        grouped[str(row["model_class"])].append(row)
    fields = [
        "driving_score_balanced_v1",
        "driving_score_behavior_v1",
        "driving_score_v2",
        "llm_driver_score_v1",
        "task_completion_rate",
        "crash_rate",
        "response_strict_format_rate",
        "fallback_action_rate_mean",
        "decision_latency_ms_avg",
        "episode_p95_decision_latency_ms_mean",
    ]
    summary: List[Dict[str, Any]] = []
    for model_class in sorted(grouped, key=lambda item: CLASS_ORDER.get(item, 99)):
        rows = grouped[model_class]
        item: Dict[str, Any] = {"model_class": model_class, "n_models": len(rows)}
        for field in fields:
            values = [_as_float(row.get(field)) for row in rows]
            item[f"{field}_mean"] = _mean(values)
            item[f"{field}_min"] = _min(values)
            item[f"{field}_max"] = _max(values)
        summary.append(item)
    return summary


def _validate_rates(rows: Sequence[Dict[str, Any]], fields: Sequence[str], label: str) -> List[str]:
    errors: List[str] = []
    for row in rows:
        name = row.get("model", row.get("model_class", label))
        for field in fields:
            value = _as_float(row.get(field))
            if value is None:
                continue
            if value < -1e-9 or value > 1 + 1e-9:
                errors.append(f"{label} {name}: {field}={value} outside [0,1]")
    return errors


def validate_outputs(
    model_rows: Sequence[Dict[str, Any]],
    baseline_rows: Sequence[Dict[str, Any]],
    category_rows: Sequence[Dict[str, Any]],
    included_path: Path,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    if len(model_rows) != EXPECTED_MODEL_ROWS:
        errors.append(f"Expected {EXPECTED_MODEL_ROWS} SLM/LLM rows, found {len(model_rows)}")
    if len(baseline_rows) != EXPECTED_BASELINE_ROWS:
        errors.append(f"Expected {EXPECTED_BASELINE_ROWS} baseline rows, found {len(baseline_rows)}")
    for row in model_rows:
        if _as_int(row.get("episodes")) != EXPECTED_EPISODES:
            errors.append(f"{row['model']}: episodes={row.get('episodes')}, expected {EXPECTED_EPISODES}")
    for row in baseline_rows:
        if _as_int(row.get("episodes")) != EXPECTED_EPISODES:
            errors.append(f"{row['model']}: baseline episodes={row.get('episodes')}, expected {EXPECTED_EPISODES}")
        if _as_int(row.get("errors")) not in (0, None):
            errors.append(f"{row['model']}: baseline errors={row.get('errors')}, expected 0")
    errors.extend(_validate_rates(model_rows, RATE_FIELDS, "model"))
    errors.extend(_validate_rates(baseline_rows, ["task_completion_rate", "crash_rate"], "baseline"))

    expected_category_count = len(CATEGORY_FIELDS)
    actual_category_count = sum(1 for field, _label in CATEGORY_FIELDS if field in (category_rows[0] if category_rows else {}))
    if actual_category_count != expected_category_count:
        errors.append(f"Expected {expected_category_count} category fields, found {actual_category_count}")

    included = {row["model"]: row for row in _read_csv(included_path)}
    qwen = next((row for row in model_rows if row["model"] == "qwen3:0.6b"), None)
    if qwen is None:
        errors.append("qwen3:0.6b final rerun missing from model summary")
    else:
        source = included.get("qwen3:0.6b", {})
        for field in ["task_completion_rate", "driving_score_balanced_v1"]:
            actual = _as_float(qwen.get(field))
            expected = _as_float(source.get(field))
            if actual is None or expected is None or abs(actual - expected) > 1e-4:
                errors.append(f"qwen3:0.6b {field} mismatch: {actual} vs inclusion {expected}")
        if _as_int(qwen.get("crashes")) != _as_int(source.get("crashes")):
            errors.append(f"qwen3:0.6b crashes mismatch: {qwen.get('crashes')} vs {source.get('crashes')}")

    if any(_as_float(row.get("llm_driver_score_v1")) is None for row in model_rows):
        warnings.append("At least one SLM/LLM row has missing llm_driver_score_v1")

    return {"passed": not errors, "errors": errors, "warnings": warnings}


def _model_label(model: str) -> str:
    return model.replace(":", "\n")


def plot_balanced_vs_llm(model_rows: Sequence[Dict[str, Any]], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    label_offsets = {
        "deepseek-r1:8b": (8, 12),
        "deepseek-r1:14b": (8, -18),
        "llama3.1:8b": (8, 8),
        "llama3.2:1b": (8, -4),
    }
    for model_class, color in CLASS_COLORS.items():
        rows = [row for row in model_rows if row.get("model_class") == model_class]
        xs = [_as_float(row.get("driving_score_balanced_v1")) for row in rows]
        ys = [_as_float(row.get("llm_driver_score_v1")) for row in rows]
        ax.scatter(xs, ys, s=68, label=model_class, color=color, alpha=0.9, edgecolor="white", linewidth=0.8)
        for row, x, y in zip(rows, xs, ys):
            if x is not None and y is not None:
                offset = label_offsets.get(str(row["model"]), (4, 4))
                ax.annotate(_model_label(str(row["model"])), (x, y), xytext=offset, textcoords="offset points", fontsize=8)
    ax.set_xlabel("Balanced driving score")
    ax.set_ylabel("LLM driver score")
    ax.set_title("Stress V2: driving behavior/task score vs LLM protocol score")
    ax.set_xlim(-0.02, 0.45)
    ax.set_ylim(0.35, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save_figure(fig, out_dir / "figure_01_balanced_vs_llm_score")


def plot_category_heatmap(category_rows: Sequence[Dict[str, Any]], out_dir: Path) -> None:
    labels = [label for _field, label in CATEGORY_FIELDS]
    models = [_model_label(str(row["model"])) for row in category_rows]
    matrix = [
        [(_as_float(row.get(field)) if _as_float(row.get(field)) is not None else 0.0) for field, _label in CATEGORY_FIELDS]
        for row in category_rows
    ]
    fig, ax = plt.subplots(figsize=(11.8, 6.8))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_title("Stress V2 category success rates")
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white" if value < 0.55 else "black")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="Success rate")
    fig.tight_layout()
    _save_figure(fig, out_dir / "figure_02_category_success_heatmap")


def plot_failure_heatmap(failure_rows: Sequence[Dict[str, Any]], out_dir: Path) -> None:
    fields = [
        "crash_rate",
        "passive_trap_failure_rate",
        "timely_maneuver_success_rate",
        "lane_change_shield_rate_mean",
        "longitudinal_safety_shield_rate_mean",
        "flow_recovery_shield_rate_mean",
        "fallback_action_rate_mean",
        "response_strict_format_rate",
        "low_speed_blocking_rate_mean",
    ]
    labels = [
        "Crash",
        "Passive trap",
        "Timely maneuver\n(good)",
        "Lane shield",
        "Longitudinal shield",
        "Flow recovery",
        "Fallback",
        "Strict format\n(good)",
        "Low-speed block",
    ]
    models = [_model_label(str(row["model"])) for row in failure_rows]
    matrix = [
        [(_as_float(row.get(field)) if _as_float(row.get(field)) is not None else 0.0) for field in fields]
        for row in failure_rows
    ]
    fig, ax = plt.subplots(figsize=(10.6, 6.8))
    image = ax.imshow(matrix, aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.set_title("Stress V2 failure, intervention, and protocol diagnostic rates")
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white" if value < 0.65 else "black")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02, label="Rate")
    fig.tight_layout()
    _save_figure(fig, out_dir / "figure_03_failure_mechanism_heatmap")


def plot_class_summary(class_rows: Sequence[Dict[str, Any]], out_dir: Path) -> None:
    classes = [str(row["model_class"]) for row in class_rows]
    x = list(range(len(classes)))
    balanced = [_as_float(row.get("driving_score_balanced_v1_mean")) or 0.0 for row in class_rows]
    llm = [_as_float(row.get("llm_driver_score_v1_mean")) or 0.0 for row in class_rows]
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.bar([item - width / 2 for item in x], balanced, width, label="Balanced driving", color="#4C78A8")
    ax.bar([item + width / 2 for item in x], llm, width, label="LLM driver", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Class mean score")
    ax.set_title("Stress V2 descriptive class means")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, out_dir / "figure_04_class_summary")


def _save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=220)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def _md_table(rows: Sequence[Dict[str, Any]], fields: Sequence[str], limit: int | None = None) -> str:
    selected = list(rows[:limit] if limit is not None else rows)
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in selected:
        values = [_format_md(row.get(field)) for field in fields]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _format_md(value: Any) -> str:
    if value is None or value == "":
        return ""
    numeric = _as_float(value)
    if numeric is not None:
        return f"{numeric:.4f}".rstrip("0").rstrip(".")
    return str(value).replace("|", "\\|")


def write_reports(
    out_dir: Path,
    model_rows: Sequence[Dict[str, Any]],
    baseline_rows: Sequence[Dict[str, Any]],
    category_rows: Sequence[Dict[str, Any]],
    class_rows: Sequence[Dict[str, Any]],
    validation: Dict[str, Any],
    included_path: Path,
    excluded_path: Path,
    baseline_path: Path,
) -> None:
    excluded_count = len(_read_csv(excluded_path)) if excluded_path.exists() else 0
    ranked = sorted(model_rows, key=lambda item: item.get("driving_score_balanced_v1") or -1, reverse=True)
    baseline_ranked = sorted(baseline_rows, key=lambda item: item.get("driving_score_balanced_v1") or -1, reverse=True)
    category_means = {
        label: _mean(_as_float(row.get(field)) for row in category_rows)
        for field, label in CATEGORY_FIELDS
    }
    hard_categories = sorted(category_means.items(), key=lambda item: item[1] if item[1] is not None else 99)[:3]

    report = f"""# Stress V2 Model Comparison Analysis

## Scope

This bundle is a descriptive Stress V2 diagnostic comparison. It uses the finalized SLM/LLM inclusion set and keeps non-LLM baselines as a separate calibration surface. It is not a claim-valid leaderboard and it does not run hypothesis tests.

- Included SLM/LLM runs: {len(model_rows)}
- Excluded or superseded runs recorded: {excluded_count}
- Non-LLM calibration baselines: {len(baseline_rows)}
- Episode count per included SLM/LLM run: {EXPECTED_EPISODES}
- Inclusion file: `{included_path.relative_to(REPO_ROOT)}`
- Baseline file: `{baseline_path.relative_to(REPO_ROOT)}`

## Main SLM/LLM Ranking

Sorted by `driving_score_balanced_v1`, which combines behavior quality with task-oriented benchmark performance.

{_md_table(ranked, ["model_class", "model", "task_completion_rate", "crash_rate", "driving_score_balanced_v1", "driving_score_behavior_v1", "driving_score_v2", "llm_driver_score_v1", "decision_latency_ms_avg"])}

## Failure-Aware Observations

- Best balanced driving score in this inclusion set: `{ranked[0]["model"]}` at {_format_md(ranked[0].get("driving_score_balanced_v1"))}.
- Highest LLM protocol score: `{max(model_rows, key=lambda item: item.get("llm_driver_score_v1") or -1)["model"]}` at {_format_md(max(model_rows, key=lambda item: item.get("llm_driver_score_v1") or -1).get("llm_driver_score_v1"))}.
- Hardest category means: {", ".join(f"{name}={_format_md(value)}" for name, value in hard_categories)}.
- Crash rates and passive-trap failures remain essential context; a high LLM score alone does not establish strong driving behavior.

## Category Success Snapshot

{_md_table(category_rows, ["model", "driving_score_balanced_v1", *[field for field, _label in CATEGORY_FIELDS]], limit=10)}

## Non-LLM Calibration Snapshot

Non-LLM baselines are shown separately because they do not evaluate language-model output contracts or parser/runtime behavior.

{_md_table(baseline_ranked, ["model", "baseline_level", "baseline_control_mode", "task_completion_rate", "crash_rate", "driving_score_balanced_v1", "driving_score_behavior_v1", "driving_score_v2"], limit=16)}

## Validation

- Validation passed: `{validation["passed"]}`
- Errors: {len(validation["errors"])}
- Warnings: {len(validation["warnings"])}

"""
    if validation["errors"]:
        report += "\n### Validation Errors\n\n" + "\n".join(f"- {item}" for item in validation["errors"]) + "\n"
    if validation["warnings"]:
        report += "\n### Validation Warnings\n\n" + "\n".join(f"- {item}" for item in validation["warnings"]) + "\n"
    (out_dir / "analysis_report.md").write_text(report, encoding="utf-8")

    stats = f"""# Stress V2 Stats Appendix

## Unit Of Analysis

The primary unit is one completed 120-case benchmark run per model. Episode-level metrics are used for within-run descriptive summaries such as p95 latency, but this bundle does not treat episodes as independent model-level replications.

## Descriptive Class Summary

{_md_table(class_rows, list(class_rows[0].keys()) if class_rows else [])}

## Statistical Boundary

No hypothesis tests are reported in this Step 2 bundle. There is one final included campaign run per model, so between-model inference would be overconfident. The output is suitable for diagnostic ranking, failure analysis, and deciding which models/categories deserve reruns.

## Validation Policy

- Expected SLM/LLM rows: {EXPECTED_MODEL_ROWS}
- Expected baseline rows: {EXPECTED_BASELINE_ROWS}
- Expected episodes per row: {EXPECTED_EPISODES}
- qwen3:0.6b rerun is checked against the final inclusion record.
- Rate fields are checked to be within `[0, 1]`.
"""
    (out_dir / "stats_appendix.md").write_text(stats, encoding="utf-8")

    catalog = """# Stress V2 Figure Catalog

## Figure 1: Balanced Driving Score vs LLM Score

- File: `figures/figure_01_balanced_vs_llm_score.png`
- Purpose: separate executed driving quality from LLM protocol/runtime quality.
- Key reading: models can have high LLM protocol scores while still failing task-heavy driving categories.

## Figure 2: Category Success Heatmap

- File: `figures/figure_02_category_success_heatmap.png`
- Purpose: show which Stress V2 task families drive each model's score.
- Key reading: low aggregate score should be traced to concrete categories rather than treated as a single opaque failure.

## Figure 3: Failure Mechanism Heatmap

- File: `figures/figure_03_failure_mechanism_heatmap.png`
- Purpose: expose crash, passive-trap, intervention, parser, and runtime failure modes.
- Key reading: similar balanced scores can come from different mechanisms; columns marked "good" are positive diagnostic rates.

## Figure 4: Class Summary

- File: `figures/figure_04_class_summary.png`
- Purpose: provide a compact descriptive class-level view.
- Key reading: this is descriptive only; it is not a hypothesis test about model classes.
"""
    (out_dir / "figure_catalog.md").write_text(catalog, encoding="utf-8")


def run(args: argparse.Namespace) -> Dict[str, Any]:
    included_path = _resolve_path(args.included)
    excluded_path = _resolve_path(args.excluded)
    baseline_path = _resolve_path(args.baselines)
    out_dir = _resolve_path(args.output_dir)
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    model_rows, notes = build_model_rows(included_path)
    baseline_rows = build_baseline_rows(baseline_path)
    category_rows = build_category_rows(model_rows)
    failure_rows = build_failure_rows(model_rows)
    class_rows = build_class_rows(model_rows)
    validation = validate_outputs(model_rows, baseline_rows, category_rows, included_path)
    validation["warnings"].extend(notes)

    _write_csv(out_dir / "model_summary.csv", model_rows, MODEL_SUMMARY_FIELDS)
    _write_csv(out_dir / "baseline_summary.csv", baseline_rows, BASELINE_SUMMARY_FIELDS)
    _write_csv(
        out_dir / "category_success_table.csv",
        category_rows,
        ["model_class", "model", "driving_score_balanced_v1", *[field for field, _label in CATEGORY_FIELDS], "category_success_mean"],
    )
    _write_csv(out_dir / "failure_mechanism_table.csv", failure_rows, ["model_class", "model", *FAILURE_FIELDS])
    class_fields = list(class_rows[0].keys()) if class_rows else ["model_class", "n_models"]
    _write_csv(out_dir / "class_summary.csv", class_rows, class_fields)

    plot_balanced_vs_llm(model_rows, figures_dir)
    plot_category_heatmap(category_rows, figures_dir)
    plot_failure_heatmap(failure_rows, figures_dir)
    plot_class_summary(class_rows, figures_dir)

    write_reports(out_dir, model_rows, baseline_rows, category_rows, class_rows, validation, included_path, excluded_path, baseline_path)
    (out_dir / "validation_summary.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8")
    if not validation["passed"]:
        raise RuntimeError("Validation failed; see validation_summary.json")
    return validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--included", default=str(DEFAULT_INCLUDED), help="Final included SLM/LLM runs CSV.")
    parser.add_argument("--excluded", default=str(DEFAULT_EXCLUDED), help="Excluded/superseded run CSV.")
    parser.add_argument("--baselines", default=str(DEFAULT_BASELINES), help="Final non-LLM baseline summary CSV.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="Output analysis bundle directory.")
    return parser.parse_args()


def main() -> None:
    validation = run(parse_args())
    print(json.dumps(validation, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

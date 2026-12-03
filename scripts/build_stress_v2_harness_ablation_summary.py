"""Summarize DiLu-Ollama Stress V2 prompt-profile ablation runs."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


FIELDS = (
    "model",
    "prompt_profile",
    "episodes",
    "balanced",
    "task_completion_rate",
    "crash_rate",
    "response_strict_format_rate",
    "fallback_action_rate_mean",
    "decision_latency_ms_avg",
    "stop_episode_rate",
    "near_stop_episode_rate",
    "low_speed_blocking_rate_mean",
    "lane_change_rate_mean",
    "passive_trap_failure_rate",
    "missed_overtake_opportunity_rate",
    "intent_resolver_used_rate_mean",
    "benchmark_result_valid",
    "scientific_validity_status",
    "source_report",
)

CATEGORY_DELTA_FIELDS = (
    "model",
    "category",
    "cases",
    "legacy_completion",
    "harness_completion",
    "completion_delta",
    "legacy_balanced",
    "harness_balanced",
    "balanced_delta",
    "legacy_passive_trap_rate",
    "harness_passive_trap_rate",
    "passive_trap_delta",
    "legacy_missed_overtake_rate",
    "harness_missed_overtake_rate",
    "missed_overtake_delta",
)


def _candidate_report_paths(runs_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for path in runs_dir.rglob("eval_compare_*.json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        paths.append(path)
    return paths


def _row_from_aggregate(profile: str, source: Path, aggregate: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": aggregate.get("model"),
        "prompt_profile": aggregate.get("prompt_profile") or profile,
        "episodes": aggregate.get("episodes"),
        "balanced": aggregate.get("driving_score_balanced_v1"),
        "task_completion_rate": aggregate.get("task_completion_rate"),
        "crash_rate": aggregate.get("crash_rate"),
        "response_strict_format_rate": aggregate.get("response_strict_format_rate"),
        "fallback_action_rate_mean": aggregate.get("fallback_action_rate_mean"),
        "decision_latency_ms_avg": aggregate.get("decision_latency_ms_avg"),
        "stop_episode_rate": aggregate.get("stop_episode_rate"),
        "near_stop_episode_rate": aggregate.get("near_stop_episode_rate"),
        "low_speed_blocking_rate_mean": aggregate.get("low_speed_blocking_rate_mean"),
        "lane_change_rate_mean": aggregate.get("lane_change_rate_mean"),
        "passive_trap_failure_rate": aggregate.get("passive_trap_failure_rate"),
        "missed_overtake_opportunity_rate": aggregate.get("missed_overtake_opportunity_rate"),
        "intent_resolver_used_rate_mean": aggregate.get("intent_resolver_used_rate_mean"),
        "benchmark_result_valid": aggregate.get("benchmark_result_valid"),
        "scientific_validity_status": aggregate.get("scientific_validity_status"),
        "source_report": str(source),
        "_benchmark_by_category": aggregate.get("benchmark_by_category") or {},
    }


def load_rows_from_reports(report_paths: list[Path]) -> list[dict[str, Any]]:
    rows_by_key: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
    for path in sorted(report_paths):
        payload = json.loads(path.read_text(encoding="utf-8"))
        profile = str(payload.get("prompt_profile") or "unknown")
        for aggregate in payload.get("aggregates", []):
            row = _row_from_aggregate(profile, path, aggregate)
            key = (str(row["model"]), str(row["prompt_profile"]))
            mtime = path.stat().st_mtime
            current = rows_by_key.get(key)
            if current is None or mtime >= current[0]:
                rows_by_key[key] = (mtime, row)
    rows = [row for _, row in rows_by_key.values()]
    rows.sort(key=lambda item: (str(item["model"]), str(item["prompt_profile"])))
    return rows


def load_rows(runs_dir: Path) -> list[dict[str, Any]]:
    return load_rows_from_reports(_candidate_report_paths(runs_dir))


def _float(value: Any) -> float:
    return float(value or 0.0)


def _int(value: Any) -> int:
    return int(value or 0)


def _pct(value: Any) -> str:
    return f"{100.0 * _float(value):.1f}%"


def _pp(value: Any) -> str:
    return f"{100.0 * _float(value):.1f} pp"


def paired_deltas(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(str(row["model"]), {})[str(row["prompt_profile"])] = row
    deltas: list[dict[str, Any]] = []
    for model, profiles in sorted(by_model.items()):
        legacy = profiles.get("legacy_dilu_like")
        harness = profiles.get("harness_v2")
        if legacy is None or harness is None:
            continue
        deltas.append(
            {
                "model": model,
                "balanced_delta": round(_float(harness["balanced"]) - _float(legacy["balanced"]), 4),
                "completion_delta": round(
                    _float(harness["task_completion_rate"]) - _float(legacy["task_completion_rate"]),
                    4,
                ),
                "crash_delta": round(_float(harness["crash_rate"]) - _float(legacy["crash_rate"]), 4),
                "strict_delta": round(
                    _float(harness["response_strict_format_rate"]) - _float(legacy["response_strict_format_rate"]),
                    4,
                ),
                "fallback_delta": round(
                    _float(harness["fallback_action_rate_mean"]) - _float(legacy["fallback_action_rate_mean"]),
                    4,
                ),
                "latency_delta_ms": round(
                    _float(harness["decision_latency_ms_avg"]) - _float(legacy["decision_latency_ms_avg"]),
                    3,
                ),
            }
        )
    return deltas


def category_profile_deltas(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(str(row["model"]), {})[str(row["prompt_profile"])] = row

    deltas: list[dict[str, Any]] = []
    for model, profiles in sorted(by_model.items()):
        legacy = profiles.get("legacy_dilu_like")
        harness = profiles.get("harness_v2")
        if legacy is None or harness is None:
            continue
        legacy_categories = legacy.get("_benchmark_by_category") or {}
        harness_categories = harness.get("_benchmark_by_category") or {}
        categories = sorted(set(legacy_categories) | set(harness_categories))
        for category in categories:
            legacy_row = legacy_categories.get(category) or {}
            harness_row = harness_categories.get(category) or {}
            cases = max(_int(legacy_row.get("benchmark_case_count")), _int(harness_row.get("benchmark_case_count")))
            legacy_completion = _float(legacy_row.get("task_completion_rate"))
            harness_completion = _float(harness_row.get("task_completion_rate"))
            legacy_balanced = _float(legacy_row.get("driving_score_balanced_v1"))
            harness_balanced = _float(harness_row.get("driving_score_balanced_v1"))
            legacy_passive = _float(legacy_row.get("passive_trap_failure_rate"))
            harness_passive = _float(harness_row.get("passive_trap_failure_rate"))
            legacy_missed = _float(legacy_row.get("missed_overtake_opportunity_rate"))
            harness_missed = _float(harness_row.get("missed_overtake_opportunity_rate"))
            deltas.append(
                {
                    "model": model,
                    "category": category,
                    "cases": cases,
                    "legacy_completion": round(legacy_completion, 4),
                    "harness_completion": round(harness_completion, 4),
                    "completion_delta": round(harness_completion - legacy_completion, 4),
                    "legacy_balanced": round(legacy_balanced, 4),
                    "harness_balanced": round(harness_balanced, 4),
                    "balanced_delta": round(harness_balanced - legacy_balanced, 4),
                    "legacy_passive_trap_rate": round(legacy_passive, 4),
                    "harness_passive_trap_rate": round(harness_passive, 4),
                    "passive_trap_delta": round(harness_passive - legacy_passive, 4),
                    "legacy_missed_overtake_rate": round(legacy_missed, 4),
                    "harness_missed_overtake_rate": round(harness_missed, 4),
                    "missed_overtake_delta": round(harness_missed - legacy_missed, 4),
                }
            )
    return deltas


def write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...] | list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _analysis_scope(rows: list[dict[str, Any]], label: str | None) -> tuple[int, str]:
    episode_counts = sorted({_int(row.get("episodes")) for row in rows if row.get("episodes") is not None})
    case_count = episode_counts[0] if len(episode_counts) == 1 else 0
    if label:
        return case_count, label
    if case_count == 120:
        return case_count, "full 120-case Stress V2 suite"
    if case_count:
        return case_count, f"{case_count}-case Stress V2 subset"
    return case_count, "Stress V2 harness-ablation case set"


def _row(rows: list[dict[str, Any]], model: str, profile: str) -> dict[str, Any]:
    return next((item for item in rows if item["model"] == model and item["prompt_profile"] == profile), {})


def _delta(deltas: list[dict[str, Any]], model: str) -> dict[str, Any]:
    return next((item for item in deltas if item["model"] == model), {})


def write_reports(
    out_dir: Path,
    rows: list[dict[str, Any]],
    deltas: list[dict[str, Any]],
    category_deltas: list[dict[str, Any]],
    case_set: str | None,
    analysis_label: str | None,
) -> None:
    generated = datetime.now().isoformat(timespec="seconds")
    case_count, scope = _analysis_scope(rows, analysis_label)
    total_episodes = sum(_int(row.get("episodes")) for row in rows)
    qwen_h = _row(rows, "qwen3:0.6b", "harness_v2")
    qwen_l = _row(rows, "qwen3:0.6b", "legacy_dilu_like")
    llama_h = _row(rows, "llama3.2:1b", "harness_v2")
    llama_l = _row(rows, "llama3.2:1b", "legacy_dilu_like")
    qwen_delta = _delta(deltas, "qwen3:0.6b")
    llama_delta = _delta(deltas, "llama3.2:1b")

    analysis = f"""# Stress V2 Harness Ablation Analysis

Generated: {generated}

## Analysis Question

This bundle tests whether the DiLu-Ollama `harness_v2` prompt/runtime profile changes local SLM behavior relative to a `legacy_dilu_like` profile on the {scope}. The comparison is descriptive over deterministic cases, not a population-level hypothesis test.

## Artifact Inventory

- Case set: `{case_set or 'not recorded'}`.
- Profiles: `legacy_dilu_like` and `harness_v2`.
- Models: `qwen3:0.6b` and `llama3.2:1b`.
- Unit of analysis: {case_count or 'unknown'} deterministic cases per model/profile condition.
- Total episodes: {total_episodes}.
- Category delta table: `category_profile_deltas.csv`.

## Key Findings

1. For `qwen3:0.6b`, balanced score changes from {_float(qwen_l.get("balanced")):.4f} to {_float(qwen_h.get("balanced")):.4f}, completion changes from {_pct(qwen_l.get("task_completion_rate"))} to {_pct(qwen_h.get("task_completion_rate"))}, and crash rate changes from {_pct(qwen_l.get("crash_rate"))} to {_pct(qwen_h.get("crash_rate"))}.
2. For `llama3.2:1b`, balanced score changes from {_float(llama_l.get("balanced")):.4f} to {_float(llama_h.get("balanced")):.4f}, completion changes from {_pct(llama_l.get("task_completion_rate"))} to {_pct(llama_h.get("task_completion_rate"))}, and strict-format rate changes from {_pct(llama_l.get("response_strict_format_rate"))} to {_pct(llama_h.get("response_strict_format_rate"))}.
3. The strongest supported claim is bounded diagnosability over deterministic Stress V2 cases. The harness effect is model- and category-dependent and remains failure-analysis evidence.
4. The harness does not establish robust autonomous-driving competence.

## Paired Deltas

| model | balanced delta | completion delta | crash delta | strict delta | fallback delta | latency delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3:0.6b | {_float(qwen_delta.get("balanced_delta")):.4f} | {_pp(qwen_delta.get("completion_delta"))} | {_pp(qwen_delta.get("crash_delta"))} | {_pp(qwen_delta.get("strict_delta"))} | {_pp(qwen_delta.get("fallback_delta"))} | {_float(qwen_delta.get("latency_delta_ms")):.1f} ms |
| llama3.2:1b | {_float(llama_delta.get("balanced_delta")):.4f} | {_pp(llama_delta.get("completion_delta"))} | {_pp(llama_delta.get("crash_delta"))} | {_pp(llama_delta.get("strict_delta"))} | {_pp(llama_delta.get("fallback_delta"))} | {_float(llama_delta.get("latency_delta_ms")):.1f} ms |

## Category Delta Table

`category_profile_deltas.csv` records completion, balanced-score, passive-trap, and missed-overtake deltas for each model/category pair. It has {len(category_deltas)} rows.

## Caveats

- `legacy_dilu_like` is a default-like prompt profile, not a recovered byte-identical original DiLu runtime.
- The comparison disables the intent resolver to isolate prompt/runtime harness effects.
- Results are descriptive over deterministic cases and remain `failure_analysis_only`.
"""
    (out_dir / "analysis-report.md").write_text(analysis, encoding="utf-8")

    stats = f"""# Stress V2 Harness Ablation Stats Appendix

Generated: {generated}

The ablation uses paired deterministic case sets but reports descriptive aggregate differences only. No population-level hypothesis test is reported because each model/profile condition is one deterministic {case_count or 'unknown'}-case campaign rather than repeated random seeds.

Primary table: `ablation_summary.csv`.
Paired differences: `paired_deltas.csv`.
Category differences: `category_profile_deltas.csv`.

All rows should be interpreted as `failure_analysis_only`.
"""
    (out_dir / "stats-appendix.md").write_text(stats, encoding="utf-8")

    catalog = f"""# Stress V2 Harness Ablation Figure Catalog

## Figure 1: harness_ablation_balanced_completion.pdf

- Purpose: Show how `harness_v2` changes balanced score and task completion relative to `legacy_dilu_like`.
- Data source: `ablation_summary.csv`.
- What to notice: profile effects are bounded and should be interpreted with crash, strict-format, fallback, and category-delta metrics.
- Caveat: deterministic {case_count or 'unknown'}-case campaign, not a naturalistic traffic population.

## Figure 2: harness_ablation_category_completion_delta.pdf

- Purpose: Show where completion changes by Stress V2 category.
- Data source: `category_profile_deltas.csv`.
- What to notice: category-level gains or regressions identify repair targets rather than competence proof.
- Caveat: each category has a designed deterministic case set.
"""
    (out_dir / "figure-catalog.md").write_text(catalog, encoding="utf-8")

    manifest = f"""# Stress V2 Harness Ablation Manifest

- Generated: {generated}
- Scope: {scope}
- Case set: `{case_set or 'not recorded'}`
- Output directory: `{out_dir}`
- Total aggregate rows: {len(rows)}
- Total episodes: {total_episodes}
- Required profiles: `legacy_dilu_like`, `harness_v2`
- Required models: `qwen3:0.6b`, `llama3.2:1b`
- Intent resolver: disabled for the planned Step 11 ablation

## Files

- `ablation_summary.csv`
- `paired_deltas.csv`
- `category_profile_deltas.csv`
- `analysis-report.md`
- `stats-appendix.md`
- `figure-catalog.md`
- `figures/harness_ablation_balanced_completion.pdf`
- `figures/harness_ablation_category_completion_delta.pdf`

## Claim Boundary

This bundle supports bounded local-SLM runtime-harness diagnosis only. It does not establish autonomous-driving competence.
"""
    (out_dir / "MANIFEST.md").write_text(manifest, encoding="utf-8")


def write_figure(out_dir: Path, rows: list[dict[str, Any]], category_deltas: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        (out_dir / "figure-generation-warning.txt").write_text(str(exc), encoding="utf-8")
        return

    models = sorted({str(row["model"]) for row in rows})
    profiles = ["legacy_dilu_like", "harness_v2"]
    colors = {"legacy_dilu_like": "#999999", "harness_v2": "#0072B2"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    for ax, metric, ylabel in [
        (axes[0], "balanced", "Balanced score"),
        (axes[1], "task_completion_rate", "Completion rate"),
    ]:
        x_positions = range(len(models))
        width = 0.36
        for offset, profile in [(-width / 2, "legacy_dilu_like"), (width / 2, "harness_v2")]:
            values = [
                _float(next(row for row in rows if row["model"] == model and row["prompt_profile"] == profile)[metric])
                for model in models
            ]
            ax.bar([x + offset for x in x_positions], values, width=width, label=profile, color=colors[profile])
        ax.set_xticks(list(x_positions))
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ymax = max(0.45, max(_float(row.get(metric)) for row in rows) * 1.25)
        ax.set_ylim(0, min(1.0, ymax) if metric == "task_completion_rate" else ymax)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    axes[1].legend(frameon=False, fontsize=8)
    figures = out_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "harness_ablation_balanced_completion.pdf")
    fig.savefig(figures / "harness_ablation_balanced_completion.png", dpi=300)
    plt.close(fig)

    if not category_deltas:
        return

    category_order = sorted({str(row["category"]) for row in category_deltas})
    fig_height = max(3.0, 0.25 * len(category_order) + 1.0)
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, fig_height), sharey=True, constrained_layout=True)
    if len(models) == 1:
        axes = [axes]
    for ax, model in zip(axes, models):
        values = [
            _float(
                next(
                    row
                    for row in category_deltas
                    if row["model"] == model and row["category"] == category
                )["completion_delta"]
            )
            for category in category_order
        ]
        colors_delta = ["#0072B2" if value >= 0 else "#D55E00" for value in values]
        ax.barh(category_order, values, color=colors_delta)
        ax.axvline(0.0, color="#333333", linewidth=0.8)
        ax.set_title(model)
        ax.set_xlabel("Completion delta")
        ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    fig.savefig(figures / "harness_ablation_category_completion_delta.pdf")
    fig.savefig(figures / "harness_ablation_category_completion_delta.png", dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="results/analysis/stress_v2_harness_ablation_20260624/runs")
    parser.add_argument(
        "--report",
        action="append",
        default=[],
        help="Explicit eval_compare JSON report. Can be repeated; latest row per model/profile is retained.",
    )
    parser.add_argument("--output-dir", default="results/analysis/stress_v2_harness_ablation_20260624")
    parser.add_argument("--case-set", default=None)
    parser.add_argument("--analysis-label", default=None)
    parser.add_argument("--expected-rows", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_paths = [Path(item) for item in args.report]
    rows = load_rows_from_reports(report_paths) if report_paths else load_rows(runs_dir)
    if len(rows) != args.expected_rows:
        raise ValueError(f"Expected {args.expected_rows} model/profile aggregate rows; found {len(rows)}.")
    deltas = paired_deltas(rows)
    category_deltas = category_profile_deltas(rows)
    write_csv(out_dir / "ablation_summary.csv", rows, FIELDS)
    write_csv(
        out_dir / "paired_deltas.csv",
        deltas,
        ["model", "balanced_delta", "completion_delta", "crash_delta", "strict_delta", "fallback_delta", "latency_delta_ms"],
    )
    write_csv(out_dir / "category_profile_deltas.csv", category_deltas, CATEGORY_DELTA_FIELDS)
    write_reports(out_dir, rows, deltas, category_deltas, args.case_set, args.analysis_label)
    write_figure(out_dir, rows, category_deltas)
    print(f"Wrote ablation summary bundle: {out_dir}")


if __name__ == "__main__":
    main()

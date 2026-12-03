"""Generate paper-facing Stress V2 synthesis from analysis bundles."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPARISON_DIR = REPO_ROOT / "results" / "analysis" / "stress_v2_model_comparison_20260622"
DEFAULT_FAILURE_DIR = REPO_ROOT / "results" / "analysis" / "stress_v2_failure_cases_20260622"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "analysis" / "stress_v2_paper_synthesis_20260622"

CATEGORY_FIELDS = [
    ("mandatory_overtake_success_rate", "mandatory overtake"),
    ("timed_gap_overtake_success_rate", "timed gap overtake"),
    ("traffic_jam_escape_success_rate", "traffic jam escape"),
    ("traffic_jam_patience_success_rate", "traffic jam patience"),
    ("multi_lane_route_discipline_success_rate", "multi-lane route discipline"),
    ("bottleneck_merge_success_rate", "bottleneck merge pressure"),
    ("cut_in_recovery_success_rate", "cut-in recovery"),
    ("false_opening_stability_success_rate", "false-opening stability"),
    ("dense_four_lane_flow_success_rate", "dense four-lane flow"),
    ("stop_go_wave_response_success_rate", "stop-go wave response"),
]


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt(value: Any, digits: int = 3) -> str:
    number = _float(value)
    if number is None:
        return str(value) if value not in (None, "") else "n/a"
    return f"{number:.{digits}f}".rstrip("0").rstrip(".")


def _pct(value: Any) -> str:
    number = _float(value)
    if number is None:
        return "n/a"
    return f"{100.0 * number:.1f}%"


def _md_table(rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> str:
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")).replace("|", "\\|") for field in fields) + " |")
    return "\n".join(lines)


def _top_models(model_rows: Sequence[Dict[str, str]], n: int = 5) -> List[Dict[str, Any]]:
    ranked = sorted(model_rows, key=lambda row: _float(row.get("driving_score_balanced_v1")) or -1.0, reverse=True)
    return [
        {
            "model": row["model"],
            "class": row["model_class"],
            "balanced": _fmt(row.get("driving_score_balanced_v1")),
            "task": _pct(row.get("task_completion_rate")),
            "crash": _pct(row.get("crash_rate")),
            "llm": _fmt(row.get("llm_driver_score_v1")),
        }
        for row in ranked[:n]
    ]


def _hardest_categories(category_rows: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for field, label in CATEGORY_FIELDS:
        values = [_float(row.get(field)) for row in category_rows]
        values = [value for value in values if value is not None]
        mean = sum(values) / len(values) if values else None
        successes = int(round(sum(values) * 12)) if values else 0
        results.append({"category": label, "mean_success": mean, "successes": successes})
    results.sort(key=lambda row: row["mean_success"] if row["mean_success"] is not None else 99)
    return results


def _taxonomy_totals(rows: Sequence[Dict[str, str]]) -> List[Dict[str, Any]]:
    totals: Dict[str, int] = {}
    for row in rows:
        taxonomy = row["taxonomy"]
        totals[taxonomy] = totals.get(taxonomy, 0) + int(float(row["count"]))
    return [{"taxonomy": key, "episodes": value} for key, value in sorted(totals.items(), key=lambda item: item[1], reverse=True)]


def build_synthesis(comparison_dir: Path, failure_dir: Path, output_dir: Path) -> None:
    model_rows = _read_csv(comparison_dir / "model_summary.csv")
    baseline_rows = _read_csv(comparison_dir / "baseline_summary.csv")
    category_rows = _read_csv(comparison_dir / "category_success_table.csv")
    class_rows = _read_csv(comparison_dir / "class_summary.csv")
    representative_rows = _read_csv(failure_dir / "representative_failure_cases.csv")
    taxonomy_by_model = _read_csv(failure_dir / "taxonomy_counts_by_model.csv")

    output_dir.mkdir(parents=True, exist_ok=True)

    ranked = sorted(model_rows, key=lambda row: _float(row.get("driving_score_balanced_v1")) or -1.0, reverse=True)
    best = ranked[0]
    best_baseline = max(baseline_rows, key=lambda row: _float(row.get("driving_score_balanced_v1")) or -1.0)
    deepseek_rows = [row for row in model_rows if row["model"].startswith("deepseek-r1")]
    hardest = _hardest_categories(category_rows)
    taxonomy_totals = _taxonomy_totals(taxonomy_by_model)

    paper_synthesis = f"""# Stress V2 Paper-Facing Synthesis

## One-Sentence Result Claim

Stress V2 does not show that small language models are reliable autonomous drivers; it shows that a contract-bounded runtime can expose distinct failure mechanisms in local driver agents, including early unsafe maneuvers, passive traps, fallback-dominated protocol collapse, recovery failures, and dense-flow task failures.

## Evidence Boundary

- Evaluation unit: one finalized 120-case Stress V2 campaign per SLM/LLM model.
- Model rows: {len(model_rows)} SLM/LLM runs.
- Baseline rows: {len(baseline_rows)} non-LLM calibration baselines, reported separately.
- Statistical status: descriptive only; no hypothesis tests or class-level significance claims.
- Runtime status: full-safe Ollama runs with case-level unload; action traces are not available in these lightweight artifacts, so failure analysis uses episode-level benchmark diagnostics.

## Compact Results Narrative

Across the finalized Stress V2 runs, all evaluated SLM/LLM agents remained in a failure-analysis regime rather than a claim-valid autonomy regime. The strongest balanced driving score was obtained by `{best["model"]}` (`{_fmt(best["driving_score_balanced_v1"])}`), with task completion `{_pct(best["task_completion_rate"])}` and crash rate `{_pct(best["crash_rate"])}`. This score should be read as the best diagnostic outcome in a hard benchmark, not as evidence of robust autonomous-driving competence.

The split between driving and LLM scores is central to the interpretation. Several models kept high LLM protocol scores while still failing task-heavy driving predicates. For example, `{best["model"]}` reached an LLM driver score of `{_fmt(best["llm_driver_score_v1"])}`, yet still failed most Stress V2 cases. Conversely, the DeepSeek-R1 runs illustrate a different failure mode: both DeepSeek models had zero balanced driving score and fallback-dominated execution, so their failures are better described as output-contract/runtime collapse than as ordinary driving-policy failures.

The category breakdown identifies the benchmark pressure points. The hardest categories were `{hardest[0]["category"]}` (mean success `{_pct(hardest[0]["mean_success"])}`), `{hardest[1]["category"]}` (mean success `{_pct(hardest[1]["mean_success"])}`), and `{hardest[2]["category"]}` (mean success `{_pct(hardest[2]["mean_success"])}`). These cases demand timing, patience, recovery, or dense-flow discipline rather than simply choosing a valid discrete action.

Non-LLM baselines calibrate the benchmark rather than serving as language-model contract comparisons. The strongest non-LLM baseline was `{best_baseline["model"]}` with balanced driving score `{_fmt(best_baseline["driving_score_balanced_v1"])}` and task completion `{_pct(best_baseline["task_completion_rate"])}`. This result is useful because it shows that Stress V2 remains decision-forcing even for rule-style baselines, while also reminding the reader that non-LLM baselines do not measure parser compliance, fallback dependence, or response-format quality.

## Top SLM/LLM Rows

{_md_table(_top_models(model_rows), ["model", "class", "balanced", "task", "crash", "llm"])}

## Class-Level Descriptive Summary

{_md_table([
    {
        "model_class": row["model_class"],
        "n": row["n_models"],
        "balanced_mean": _fmt(row["driving_score_balanced_v1_mean"]),
        "balanced_range": f"{_fmt(row['driving_score_balanced_v1_min'])}-{_fmt(row['driving_score_balanced_v1_max'])}",
        "llm_mean": _fmt(row["llm_driver_score_v1_mean"]),
        "crash_mean": _pct(row["crash_rate_mean"]),
    }
    for row in class_rows
], ["model_class", "n", "balanced_mean", "balanced_range", "llm_mean", "crash_mean"])}

## Failure Taxonomy Summary

{_md_table([
    {"taxonomy": row["taxonomy"], "episodes": row["episodes"]}
    for row in taxonomy_totals
], ["taxonomy", "episodes"])}

## Recommended Paper Placement

1. Main text: use balanced-vs-LLM scatter and category-success heatmap.
2. Failure analysis subsection: use failure taxonomy heatmap and 3-5 representative episodes.
3. Appendix: include full `model_summary.csv`, `baseline_summary.csv`, and `representative_failure_cases.csv`.
4. Claim boundary sentence: "These results support failure-aware benchmark diagnosis, not a final ranking of autonomous-driving competence."
"""
    (output_dir / "paper_synthesis.md").write_text(paper_synthesis, encoding="utf-8")

    figure_selection = f"""# Stress V2 Figure Selection Plan

## Main Figure A: Balanced Driving Score vs LLM Score

- Source: `results/analysis/stress_v2_model_comparison_20260622/figures/figure_01_balanced_vs_llm_score.pdf`
- Use in: main results section.
- Purpose: show that output/protocol quality and executed driving success are separable.
- Caption draft: "Stress V2 separates LLM protocol quality from executed driving behavior. Each point is one finalized 120-case model run. The x-axis reports the balanced driving score, while the y-axis reports the LLM driver score. High LLM scores do not imply high task success under decision-forcing highway stress."

## Main Figure B: Category Success Heatmap

- Source: `results/analysis/stress_v2_model_comparison_20260622/figures/figure_02_category_success_heatmap.pdf`
- Use in: main results or appendix depending on page budget.
- Purpose: show which scenario families create the failures.
- Caption draft: "Stress V2 category success rates reveal that failures concentrate in timing, patience, and dense-flow tasks. Dark cells indicate categories where a model completed few or no cases. This view prevents the aggregate score from hiding qualitatively different failure modes."

## Supporting Figure C: Failure Taxonomy By Model

- Source: `results/analysis/stress_v2_failure_cases_20260622/figures/figure_01_failure_taxonomy_by_model.pdf`
- Use in: failure analysis subsection.
- Purpose: explain mechanisms rather than merely ranking models.
- Caption draft: "Representative failure taxonomy counts separate policy defects from protocol/runtime collapse. DeepSeek-R1 runs are fallback-dominated, whereas Qwen, Llama, and Gemma runs show different mixtures of early maneuvers, passive traps, recovery failures, and dense-flow task failures."

## Optional Appendix Figure: Failure Mechanism Heatmap

- Source: `results/analysis/stress_v2_model_comparison_20260622/figures/figure_03_failure_mechanism_heatmap.pdf`
- Use in: appendix.
- Purpose: expose crash, intervention, fallback, and strict-format rates in one diagnostic panel.
"""
    (output_dir / "figure_selection.md").write_text(figure_selection, encoding="utf-8")

    latex_snippets = f"""% Stress V2 paper/dissertation snippets.
% These snippets intentionally avoid claim-valid leaderboard language.

\\paragraph{{Stress V2 diagnostic result.}}
Across the finalized Stress V2 runs, all evaluated SLM/LLM agents remained in a failure-analysis regime rather than a claim-valid autonomy regime. The strongest balanced driving score was obtained by {best["model"]} ({_fmt(best["driving_score_balanced_v1"])}), with task completion {_pct(best["task_completion_rate"])} and crash rate {_pct(best["crash_rate"])}. We therefore interpret Stress V2 as a diagnostic benchmark for bounded driver-agent failures, not as evidence that local language models can robustly drive.

\\paragraph{{Why split driving and LLM metrics.}}
The split-score view shows that response-format and runtime reliability are not sufficient for driving success. Several models maintain high LLM driver scores while failing task-heavy categories that require timing, patience, and recovery. The DeepSeek-R1 runs form the opposite diagnostic case: their failures are fallback-dominated, indicating output-contract/runtime collapse rather than ordinary driving-policy failure.

\\paragraph{{Failure taxonomy.}}
Episode-level diagnostics separate Stress V2 failures into early unsafe maneuvers, passive traps, fallback-dominated execution, collision-dominated patience cases, recovery failures after braking, and dense-flow task failures. This taxonomy is useful because the same aggregate score can arise from different operational defects.

\\begin{{figure}}[t]
  \\centering
  \\includegraphics[width=0.85\\linewidth]{{figures/figure_01_balanced_vs_llm_score.pdf}}
  \\caption{{Stress V2 separates LLM protocol quality from executed driving behavior. Each point is one finalized 120-case model run. The x-axis reports the balanced driving score, while the y-axis reports the LLM driver score. High LLM scores do not imply high task success under decision-forcing highway stress.}}
  \\label{{fig:stress-v2-balanced-vs-llm}}
\\end{{figure}}
"""
    (output_dir / "latex_snippets.tex").write_text(latex_snippets, encoding="utf-8")

    checklist = """# Stress V2 Claim-Boundary Checklist

- [ ] Do not call the result a final leaderboard.
- [ ] Do not claim autonomous-driving competence.
- [ ] State that there is one finalized full run per model; no hypothesis tests are reported.
- [ ] Keep non-LLM baselines separate from LLM protocol comparisons.
- [ ] Explain DeepSeek-R1 as fallback/protocol collapse, not ordinary driving-policy failure.
- [ ] Report crash rate and task completion next to balanced score.
- [ ] Mention that action traces are not available in the full-safe artifacts.
- [ ] Use "failure-aware diagnostic benchmark" rather than "proof of driving ability".
"""
    (output_dir / "claim_boundary_checklist.md").write_text(checklist, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", default=str(DEFAULT_COMPARISON_DIR))
    parser.add_argument("--failure-dir", default=str(DEFAULT_FAILURE_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_synthesis(_resolve(args.comparison_dir), _resolve(args.failure_dir), _resolve(args.output_dir))
    print(f"Wrote Stress V2 paper synthesis to {_resolve(args.output_dir)}")


if __name__ == "__main__":
    main()

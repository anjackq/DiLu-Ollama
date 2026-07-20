from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Sequence

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dilu.runtime.path_utils import ensure_parent_dir, read_json_object_strict
from dilu.runtime.protocol_locks import (
    build_frozen_protocol,
    build_runtime_protocol_lock,
    build_scientific_protocol_lock,
    document_sha256,
    file_sha256,
    verify_lock_document,
    write_lock_document,
)


SENSITIVITY_FIELDS = (
    "analysis_type",
    "denominator",
    "parameter",
    "parameter_value",
    "estimate",
    "method",
)
OUTCOME_TOKENS = ("case", "episode", "trace", "score", "outcome", "result")


def load_and_validate_science_spec(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError("Science specification must be a YAML mapping.")
    _validate_science_spec(loaded)
    return loaded


def validate_sensitivity_grid(grid: Mapping[str, Any]) -> None:
    for key in grid:
        normalized = str(key).lower().replace("-", "_")
        if any(token in normalized for token in OUTCOME_TOKENS):
            raise ValueError("Sensitivity analysis rejects outcome-bearing inputs.")
    required = {
        "alpha",
        "target_power",
        "paired_denominators",
        "discordant_rates",
        "continuous_standard_deviations",
        "target_risk_differences",
        "per_model_power",
        "category_denominator",
    }
    if set(grid) != required:
        raise ValueError("Sensitivity grid fields drifted from the frozen contract.")


def build_sensitivity_rows(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    grid = spec.get("sensitivity_grid")
    if not isinstance(grid, Mapping):
        raise ValueError("Science specification requires a sensitivity grid.")
    validate_sensitivity_grid(grid)
    alpha = float(grid["alpha"])
    rows: list[dict[str, Any]] = []
    for power in grid["target_power"]:
        z_sum = _z(1.0 - alpha / 12.0) + _z(float(power))
        for denominator in grid["paired_denominators"]:
            n = int(denominator)
            for discordance in grid["discordant_rates"]:
                mde = z_sum * math.sqrt(float(discordance) / n)
                rows.append(
                    _row(
                        "paired_risk_difference_mde",
                        n,
                        "discordant_rate",
                        discordance,
                        mde,
                        "normal_paired_holm_bound",
                    )
                )
            for standard_deviation in grid["continuous_standard_deviations"]:
                mde = z_sum * float(standard_deviation) / math.sqrt(n)
                rows.append(
                    _row(
                        "continuous_mde",
                        n,
                        "standard_deviation",
                        standard_deviation,
                        mde,
                        "normal_cluster_bound",
                    )
                )
        for target in grid["target_risk_differences"]:
            for discordance in grid["discordant_rates"]:
                required = math.ceil(z_sum**2 * float(discordance) / float(target) ** 2)
                rows.append(
                    _row(
                        "discordant_pair_requirement",
                        required,
                        "target_risk_difference",
                        target,
                        required,
                        f"discordant_rate={discordance}",
                    )
                )
    for per_model_power in grid["per_model_power"]:
        value = _at_least_three_of_four(float(per_model_power))
        rows.append(
            _row(
                "global_holm_four_model_power",
                4,
                "per_model_power",
                per_model_power,
                value,
                "binomial_at_least_3_of_4",
            )
        )
    category_n = int(grid["category_denominator"])
    half_width = 1.96 * math.sqrt(0.25 / category_n)
    rows.append(
        _row(
            "category_uncertainty",
            category_n,
            "worst_case_rate",
            0.5,
            half_width,
            "normal_95pct_half_width",
        )
    )
    return rows


def render_sensitivity_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=SENSITIVITY_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row[field] for field in SENSITIVITY_FIELDS})
    return output.getvalue()


def render_sensitivity_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row["analysis_type"])
        counts[key] = counts.get(key, 0) + 1
    lines = [
        "# Stress V3 Design-Only Sensitivity Analysis",
        "",
        "This artifact uses only frozen design parameters; it contains no development or outcome data.",
        "",
        "| Analysis | Rows |",
        "|---|---:|",
    ]
    lines.extend(f"| `{key}` | {counts[key]} |" for key in sorted(counts))
    return "\n".join(lines) + "\n"


def _validate_science_spec(spec: Mapping[str, Any]) -> None:
    if spec.get("model_slots") != ["M1", "M2", "M3", "M4"]:
        raise ValueError("Science specification requires immutable M1..M4 slots.")
    panel = spec.get("provisional_model_panel")
    if not isinstance(panel, list) or len(panel) != 4:
        raise ValueError("Science specification requires four provisional models.")
    if any("digest" in item or "ollama_tag" in item for item in panel):
        raise ValueError(
            "Exact runtime model identities belong only in the runtime lock."
        )
    components = spec.get("component_tests")
    if not isinstance(components, list) or len(components) != 6:
        raise ValueError("Science specification requires six component tests.")
    component_ids = {item.get("component_id") for item in components}
    gates = spec.get("composite_gates")
    expected_gates = {
        f"H{hypothesis}-M{model}" for hypothesis in range(1, 4) for model in range(1, 5)
    }
    if not isinstance(gates, list) or len(gates) != 12:
        raise ValueError("Science specification requires 12 composite gates.")
    if {item.get("gate_id") for item in gates} != expected_gates:
        raise ValueError("Science specification requires the exact 12 composite gates.")
    if any(set(item.get("components", [])) - component_ids for item in gates):
        raise ValueError("Composite gate references an unknown component test.")
    analysis = spec.get("analysis", {})
    required_analysis = {
        "method_version": "cluster_signflip_v1",
        "sign_flip_draws": 99_999,
        "bootstrap_draws": 20_000,
        "composite_rule": "max(p_component)",
        "all_zero_shifted_p": 1.0,
    }
    if any(analysis.get(key) != value for key, value in required_analysis.items()):
        raise ValueError("Frozen statistical analysis constants drifted.")
    if analysis.get("multiplicity") != {"family": "global_holm_12", "alpha": 0.05}:
        raise ValueError("Global Holm multiplicity contract drifted.")
    annotation = spec.get("annotation", {})
    if annotation.get("labels") != [
        "LEFT",
        "IDLE",
        "RIGHT",
        "FASTER",
        "SLOWER",
        "AMBIGUOUS",
        "NONE",
    ]:
        raise ValueError("Frozen seven-label annotation vocabulary drifted.")
    if (
        annotation.get("degenerate_kappa") != "NA_DEGENERATE"
        or annotation.get("coverage_required") != "complete"
    ):
        raise ValueError("Annotation coverage or degenerate-kappa rule drifted.")
    budget = spec.get("simulator_budget", {})
    expected_budget = {
        "confirmatory_llm": 3840,
        "smoke_llm": 176,
        "smoke_non_llm": 520,
        "sealed_non_llm_diagnostics": 1560,
        "candidate_validation": 720,
        "total": 6816,
    }
    if budget != expected_budget or sum(
        value for key, value in budget.items() if key != "total"
    ) != budget.get("total"):
        raise ValueError("Simulator budget arithmetic drifted.")
    validate_sensitivity_grid(spec.get("sensitivity_grid", {}))


def _row(
    analysis_type: str,
    denominator: int,
    parameter: str,
    parameter_value: Any,
    estimate: Any,
    method: str,
) -> dict[str, Any]:
    return {
        "analysis_type": analysis_type,
        "denominator": denominator,
        "parameter": parameter,
        "parameter_value": parameter_value,
        "estimate": f"{estimate:.8f}" if isinstance(estimate, float) else estimate,
        "method": method,
    }


def _z(probability: float) -> float:
    return NormalDist().inv_cdf(probability)


def _at_least_three_of_four(power: float) -> float:
    return 4.0 * power**3 * (1.0 - power) + power**4


def _write_text(path: Path, content: str) -> None:
    ensure_parent_dir(str(path))
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(path)


def _load_json(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return loaded


def _command_sensitivity(args: argparse.Namespace) -> None:
    spec = load_and_validate_science_spec(args.spec)
    rows = build_sensitivity_rows(spec)
    csv_content = render_sensitivity_csv(rows)
    if args.dry_run:
        print(
            f"DRY-RUN sensitivity rows={len(rows)} sha256:{hashlib.sha256(csv_content.encode()).hexdigest()}"
        )
        return
    _write_text(args.output, csv_content)
    _write_text(args.output.with_suffix(".md"), render_sensitivity_markdown(rows))


def _command_science_lock(args: argparse.Namespace) -> None:
    spec = load_and_validate_science_spec(args.spec)
    expected_sensitivity = render_sensitivity_csv(build_sensitivity_rows(spec)).encode(
        "utf-8"
    )
    if args.sensitivity is None:
        if not args.dry_run:
            raise ValueError(
                "science-lock requires --sensitivity outside dry-run mode."
            )
        sensitivity_sha256 = (
            "sha256:" + hashlib.sha256(expected_sensitivity).hexdigest()
        )
    else:
        if args.sensitivity.read_bytes() != expected_sensitivity:
            raise ValueError(
                "Sensitivity artifact does not match the deterministic science specification."
            )
        sensitivity_sha256 = file_sha256(args.sensitivity)
    lock = build_scientific_protocol_lock(
        spec=spec, sensitivity_sha256=sensitivity_sha256
    )
    if args.dry_run:
        print(f"DRY-RUN science-lock {document_sha256(lock)}")
        return
    write_lock_document(args.output, lock)


def _command_runtime_lock(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"Runtime lock output already exists: {args.output}")
    lock = build_runtime_protocol_lock(
        science_lock=read_json_object_strict(
            args.science_lock,
            artifact_name="Scientific protocol lock",
        ),
        preflight=read_json_object_strict(
            args.preflight,
            artifact_name="S1 model preflight",
        ),
    )
    write_lock_document(args.output, lock)
    print(f"PASS runtime-lock {document_sha256(lock)}")


def _command_freeze(args: argparse.Namespace) -> None:
    science = _load_json(args.science_lock)
    lock = build_frozen_protocol(
        science_lock=science,
        runtime_lock=_load_json(args.runtime_lock),
        benchmark_seal=_load_json(args.seal),
        smoke_pass=_load_json(args.smoke_pass),
        run_order=science["model_slots"],
    )
    write_lock_document(args.output, lock)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and verify the frozen Stress V3 protocol chain."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    sensitivity = commands.add_parser("sensitivity")
    sensitivity.add_argument("--spec", type=Path, required=True)
    sensitivity.add_argument("--output", type=Path, required=True)
    sensitivity.add_argument("--dry-run", action="store_true")
    science = commands.add_parser("science-lock")
    science.add_argument("--spec", type=Path, required=True)
    science.add_argument("--sensitivity", type=Path)
    science.add_argument("--output", type=Path, required=True)
    science.add_argument("--dry-run", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument("--artifact", type=Path, required=True)
    runtime = commands.add_parser("runtime-lock")
    runtime.add_argument("--science-lock", type=Path, required=True)
    runtime.add_argument("--preflight", type=Path, required=True)
    runtime.add_argument("--output", type=Path, required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--science-lock", type=Path, required=True)
    freeze.add_argument("--runtime-lock", type=Path, required=True)
    freeze.add_argument("--seal", type=Path, required=True)
    freeze.add_argument("--smoke-pass", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "sensitivity":
        _command_sensitivity(args)
    elif args.command == "science-lock":
        _command_science_lock(args)
    elif args.command == "verify":
        artifact = verify_lock_document(args.artifact)
        print(f"PASS {artifact['artifact_type']} {document_sha256(artifact)}")
    elif args.command == "runtime-lock":
        _command_runtime_lock(args)
    elif args.command == "freeze":
        _command_freeze(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from dilu.runtime.protocol_locks import verify_lock_document
from scripts.stress_v3_protocol import (
    build_sensitivity_rows,
    load_and_validate_science_spec,
    render_sensitivity_csv,
    validate_sensitivity_grid,
)


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "protocol" / "iclr2027" / "stress_v3_science.yaml"
SCRIPT_PATH = ROOT / "scripts" / "stress_v3_protocol.py"


def test_science_spec_freezes_registry_statistics_and_budget() -> None:
    spec = load_and_validate_science_spec(SPEC_PATH)

    assert spec["model_slots"] == ["M1", "M2", "M3", "M4"]
    assert len(spec["provisional_model_panel"]) == 4
    assert all(
        "digest" not in item and "ollama_tag" not in item
        for item in spec["provisional_model_panel"]
    )
    assert len(spec["composite_gates"]) == 12
    assert {item["gate_id"] for item in spec["composite_gates"]} == {
        f"H{hypothesis}-M{model}" for hypothesis in range(1, 4) for model in range(1, 5)
    }
    assert len(spec["component_tests"]) == 6
    assert spec["analysis"]["method_version"] == "cluster_signflip_v1"
    assert spec["analysis"]["sign_flip_draws"] == 99_999
    assert spec["analysis"]["bootstrap_draws"] == 20_000
    assert spec["analysis"]["composite_rule"] == "max(p_component)"
    assert spec["analysis"]["all_zero_shifted_p"] == 1.0
    assert spec["analysis"]["multiplicity"] == {
        "family": "global_holm_12",
        "alpha": 0.05,
    }
    assert spec["annotation"]["labels"] == [
        "LEFT",
        "IDLE",
        "RIGHT",
        "FASTER",
        "SLOWER",
        "AMBIGUOUS",
        "NONE",
    ]
    assert spec["annotation"]["degenerate_kappa"] == "NA_DEGENERATE"
    assert spec["simulator_budget"]["total"] == 6_816
    assert (
        sum(value for key, value in spec["simulator_budget"].items() if key != "total")
        == 6_816
    )


def test_science_spec_rejects_missing_gate_and_budget_drift(tmp_path: Path) -> None:
    source = SPEC_PATH.read_text(encoding="utf-8")
    missing_gate = tmp_path / "missing_gate.yaml"
    missing_gate.write_text(
        source.replace("  - gate_id: H3-M4\n", "", 1), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="12 composite gates"):
        load_and_validate_science_spec(missing_gate)

    bad_budget = tmp_path / "bad_budget.yaml"
    bad_budget.write_text(
        source.replace("total: 6816", "total: 6815", 1), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="budget"):
        load_and_validate_science_spec(bad_budget)


def test_sensitivity_is_deterministic_and_rejects_outcome_inputs() -> None:
    spec = load_and_validate_science_spec(SPEC_PATH)
    rows = build_sensitivity_rows(spec)

    assert {row["analysis_type"] for row in rows} == {
        "paired_risk_difference_mde",
        "discordant_pair_requirement",
        "continuous_mde",
        "global_holm_four_model_power",
        "category_uncertainty",
    }
    assert render_sensitivity_csv(rows) == render_sensitivity_csv(
        build_sensitivity_rows(spec)
    )
    with pytest.raises(ValueError, match="outcome-bearing"):
        validate_sensitivity_grid({"episode_score": [0.2, 0.4]})


def test_sensitivity_csv_is_machine_readable() -> None:
    spec = load_and_validate_science_spec(SPEC_PATH)
    rendered = render_sensitivity_csv(build_sensitivity_rows(spec))
    parsed = list(csv.DictReader(rendered.splitlines()))

    assert parsed
    assert set(parsed[0]) == {
        "analysis_type",
        "denominator",
        "parameter",
        "parameter_value",
        "estimate",
        "method",
    }


def test_cli_dry_runs_write_nothing(tmp_path: Path) -> None:
    sensitivity = tmp_path / "sensitivity.csv"
    science_lock = tmp_path / "SCIENTIFIC_PROTOCOL_LOCK.json"

    sensitivity_run = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "sensitivity",
            "--spec",
            str(SPEC_PATH),
            "--output",
            str(sensitivity),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    lock_run = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "science-lock",
            "--spec",
            str(SPEC_PATH),
            "--output",
            str(science_lock),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert sensitivity_run.returncode == 0, sensitivity_run.stderr
    assert lock_run.returncode == 0, lock_run.stderr
    assert not sensitivity.exists()
    assert not science_lock.exists()
    assert "dry-run" in sensitivity_run.stdout.lower()
    assert "dry-run" in lock_run.stdout.lower()


def test_cli_writes_and_verifies_science_lock(tmp_path: Path) -> None:
    sensitivity = tmp_path / "sensitivity.csv"
    science_lock = tmp_path / "SCIENTIFIC_PROTOCOL_LOCK.json"
    commands = [
        [
            "sensitivity",
            "--spec",
            str(SPEC_PATH),
            "--output",
            str(sensitivity),
        ],
        [
            "science-lock",
            "--spec",
            str(SPEC_PATH),
            "--sensitivity",
            str(sensitivity),
            "--output",
            str(science_lock),
        ],
        ["verify", "--artifact", str(science_lock)],
    ]

    for command in commands:
        result = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *command],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    verify_lock_document(science_lock)
    assert sensitivity.with_suffix(".md").exists()


def test_science_lock_rejects_sensitivity_from_another_design(tmp_path: Path) -> None:
    sensitivity = tmp_path / "mismatched_sensitivity.csv"
    sensitivity.write_text("analysis_type,invalid\nforeign,outcome\n", encoding="utf-8")
    science_lock = tmp_path / "SCIENTIFIC_PROTOCOL_LOCK.json"

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "science-lock",
            "--spec",
            str(SPEC_PATH),
            "--sensitivity",
            str(sensitivity),
            "--output",
            str(science_lock),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "does not match" in result.stderr
    assert not science_lock.exists()

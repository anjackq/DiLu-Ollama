from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from dilu.runtime.campaign import SmokeCampaign
from dilu.runtime.campaign_schedule import build_smoke_schedule
from dilu.runtime.fault_injection import (
    FAULT_INJECTION_FIELDS,
    MANDATORY_BRANCH_IDS,
    FaultInjectionRecord,
    build_fault_injection_audit,
    validate_fault_injection_rows,
    write_fault_injection_audit,
)
from dilu.runtime.path_utils import write_json_atomic
from dilu.runtime.protocol_locks import document_sha256, write_lock_document
from dilu.runtime.smoke_gates import write_s0_artifacts
from dilu.runtime.smoke_development_selection import (
    build_smoke_development_selection,
)
from dilu.runtime.transport_probe import (
    ModelProbeReport,
    ProbedModel,
    probe_config_from_protocol,
)
from dilu.runtime.transport_probe_runner import execute_s1_transport_stage
from tests.test_transport_probe import (
    _protocol_constants,
    _s0_bundle,
    _s0_preflight,
    _science_lock,
)
from tests.test_transport_probe_runner import _DIGESTS, _report_for
from tests.stress_v3_sealing_support import sealing_bundle_for_science_lock


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_stress_v3_smoke.py"


def test_fault_injection_covers_exact_runtime_branches_without_external_calls() -> None:
    audit = build_fault_injection_audit()

    assert audit.status == "passed"
    assert audit.external_model_calls == 0
    assert audit.simulator_episodes == 0
    assert tuple(row.branch_id for row in audit.rows) == MANDATORY_BRANCH_IDS
    assert all(row.passed for row in audit.rows)
    assert all(row.evidence_sha256.startswith("sha256:") for row in audit.rows)

    rows = {row.branch_id: row for row in audit.rows}
    assert rows["strict_valid_action"].final_action_id == 3
    assert rows["recoverable_rejected_strict"].syntax_status == "invalid"
    assert rows["recoverable_rejected_strict"].fallback_action_id == 1
    assert rows["invalid_response_fallback"].error_class == "syntax_invalid"
    assert rows["empty_response_fallback"].error_class == "model_empty_output"
    assert rows["generation_timeout_fallback"].error_class == "generation_timeout"
    assert rows["unavailable_action_fallback"].action_available == "unavailable"
    assert rows["fixed_idle_fallback"].final_action_id == 1
    assert rows["transport_profile_drift"].attempt_count == 0
    assert rows["transport_profile_drift"].fail_fast
    assert rows["trace_write_failure"].error_class == "trace_write_failure"
    assert rows["trace_write_failure"].fail_fast

    for branch_id, stage in (
        ("lane_shield_override", "lane_change"),
        ("longitudinal_shield_override", "longitudinal_safety"),
        ("flow_shield_override", "low_speed_recovery"),
    ):
        row = rows[branch_id]
        assert row.shield_stage_order == (
            "lane_change",
            "longitudinal_safety",
            "low_speed_recovery",
        )
        assert row.applied_shield_stage == stage


def test_fault_audit_validation_fails_closed_on_missing_or_tampered_branch() -> None:
    rows = build_fault_injection_audit().rows

    with pytest.raises(ValueError, match="mandatory branch set"):
        validate_fault_injection_rows(rows[:-1])
    tampered = list(rows)
    tampered[0] = tampered[0].with_observed_outcome("tampered")
    with pytest.raises(ValueError, match="failed fixture"):
        validate_fault_injection_rows(tuple(tampered))
    with pytest.raises(ValueError, match="canonical action ID"):
        FaultInjectionRecord(
            branch_id="invalid_boolean_action",
            component="validation",
            expected_outcome="rejected",
            observed_outcome="rejected",
            final_action_id=True,
        )


def test_fault_audit_csv_is_deterministic_strict_and_non_overwriting(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first" / "fault_injection_audit.csv"
    second = tmp_path / "second" / "fault_injection_audit.csv"
    audit = build_fault_injection_audit()

    write_fault_injection_audit(audit, first)
    write_fault_injection_audit(audit, second)

    assert first.read_bytes() == second.read_bytes()
    header = first.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert tuple(header) == FAULT_INJECTION_FIELDS
    assert len(first.read_text(encoding="utf-8").splitlines()) == (
        len(MANDATORY_BRANCH_IDS) + 1
    )
    with pytest.raises(FileExistsError, match="already exists"):
        write_fault_injection_audit(audit, first)


def test_s1f_cli_requires_verified_s1_and_uses_zero_execution_budget(
    tmp_path: Path,
) -> None:
    root = tmp_path / "smoke"
    science_path = tmp_path / "SCIENTIFIC_PROTOCOL_LOCK.json"
    runtime_path = _prepare_mocked_s1(root, science_path)
    checkpoint = root / "campaign_checkpoint_v0001.json"
    checkpoint_before = checkpoint.read_bytes()

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--stage",
            "S1F",
            "--root",
            str(root),
            "--science-lock",
            str(science_path),
            "--runtime-lock",
            str(runtime_path),
            "--resume",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "direct_model_calls=0" in result.stdout
    assert "total_simulator_episodes=0" in result.stdout
    assert "S1F PASS branches=12" in result.stdout
    assert (root / "fault_injection_audit.csv").exists()
    assert checkpoint.read_bytes() == checkpoint_before


def test_s1f_cli_rejects_incomplete_s1_manifest(tmp_path: Path) -> None:
    root = tmp_path / "smoke"
    science_path = tmp_path / "SCIENTIFIC_PROTOCOL_LOCK.json"
    runtime_path = _prepare_mocked_s1(root, science_path)
    (root / "S1_MANIFEST.json").unlink()

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--stage",
            "S1F",
            "--root",
            str(root),
            "--science-lock",
            str(science_path),
            "--runtime-lock",
            str(runtime_path),
            "--resume",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert not (root / "fault_injection_audit.csv").exists()


def _prepare_mocked_s1(root: Path, science_path: Path) -> Path:
    science = _science_lock()
    write_lock_document(science_path, science)
    write_s0_artifacts(_s0_bundle(), root)
    schedule = build_smoke_schedule()
    campaign = SmokeCampaign.open(
        root,
        campaign_id="stress_v3_smoke",
        schedule=schedule,
    )
    reservations = _s0_preflight()["model_preflight"]["model_bindings"]
    config = probe_config_from_protocol(
        _protocol_constants(),
        native_endpoint="http://localhost:11434/api/chat",
    )

    def inspect_model(**kwargs: Any) -> ProbedModel:
        slot = kwargs["model_slot"]
        return ProbedModel(
            model_slot=slot,
            family_label=kwargs["family_label"],
            model_tag=kwargs["model_tag"],
            model_digest=_DIGESTS[slot],
        )

    def run_probes(**kwargs: Any) -> ModelProbeReport:
        model = kwargs["model"]
        reservation = next(
            item for item in reservations if item["model_slot"] == model.model_slot
        )
        return _report_for(reservation, kwargs["request_ids"])

    seal_bundle = sealing_bundle_for_science_lock(science)
    development = seal_bundle.development_document
    development_path = root / "stress_v3_development_cases.json"
    public_seal_path = root / "STRESS_V3_SEAL.json"
    science_artifact_path = root / "SCIENTIFIC_PROTOCOL_LOCK.json"
    selection_path = root / "smoke_development_selection.json"
    write_json_atomic(str(development_path), development)
    write_json_atomic(str(public_seal_path), seal_bundle.public_seal)
    write_lock_document(science_artifact_path, science)
    write_json_atomic(
        str(selection_path),
        build_smoke_development_selection(
            development,
            public_seal=seal_bundle.public_seal,
            science_lock=science,
        ),
    )

    execute_s1_transport_stage(
        campaign=campaign,
        science_lock=science,
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        benchmark_sha256=document_sha256(development),
        environment_inventory=_s0_preflight()["environment_inventory"],
        config=config,
        development_selection_path=selection_path,
        development_cases_path=development_path,
        public_seal_path=public_seal_path,
        science_lock_artifact_path=science_artifact_path,
        inspect_model=inspect_model,
        run_probes=run_probes,
    )
    return root / "RUNTIME_PROTOCOL_LOCK.json"

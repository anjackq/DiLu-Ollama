from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml
from jsonschema import ValidationError, validate

from dilu.runtime.protocol_locks import build_scientific_protocol_lock
from dilu.runtime.smoke_gates import (
    DEFAULT_MODEL_REQUESTS,
    EnvironmentInventory,
    GateRecord,
    GateSeverity,
    SourceState,
    build_s0_preflight,
    collect_git_source_state,
    collect_static_environment,
    reject_secret_like_keys,
    write_s0_artifacts,
)


ROOT = Path(__file__).resolve().parents[1]
SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64


def _science_lock() -> dict[str, object]:
    spec = yaml.safe_load(
        (ROOT / "protocol" / "iclr2027" / "stress_v3_science.yaml").read_text(
            encoding="utf-8"
        )
    )
    return build_scientific_protocol_lock(spec=spec, sensitivity_sha256=SHA_A)


def _protocol_constants() -> dict[str, object]:
    return yaml.safe_load(
        (ROOT / "configs" / "iclr2027" / "protocol_constants.yaml").read_text(
            encoding="utf-8"
        )
    )


def _source_state(*, dirty: bool = False, recorded: bool = True) -> SourceState:
    return SourceState(
        revision="a" * 40,
        dirty_paths=("dilu/runtime/example.py",) if dirty else (),
        dirty_patch_sha256=SHA_A if dirty and recorded else None,
        code_fingerprint_sha256=SHA_A,
        test_fingerprint_sha256=SHA_B,
    )


def _environment() -> EnvironmentInventory:
    return EnvironmentInventory(
        python_version="3.12.0",
        python_implementation="CPython",
        os_name="Windows",
        os_release="11",
        machine="AMD64",
        processor="x86_64",
        physical_cpu_count=8,
        logical_cpu_count=16,
        memory_total_bytes=32 * 1024**3,
        packages=(("jsonschema", "4.25.1"), ("PyYAML", "6.0.2")),
        ollama_version=None,
        ollama_status="deferred_to_s1",
    )


def _bundle(**overrides: object):
    values = {
        "science_lock": _science_lock(),
        "protocol_constants": _protocol_constants(),
        "model_requests": DEFAULT_MODEL_REQUESTS,
        "source_state": _source_state(),
        "environment": _environment(),
        "trace_schema_path": ROOT
        / "schemas"
        / "iclr2027"
        / "decision_trace.schema.json",
    }
    values.update(overrides)
    return build_s0_preflight(**values)


def test_gate_record_has_complete_machine_verifiable_contract() -> None:
    gate = GateRecord(
        gate_id="s0_zero_execution",
        inputs=("campaign_schedule",),
        denominator=1,
        predicate="direct_calls == 0 and simulator_episodes == 0",
        expected={"direct_calls": 0, "simulator_episodes": 0},
        observed={"direct_calls": 0, "simulator_episodes": 0},
        severity=GateSeverity.FATAL,
        passed=True,
        reason="S0 performs static inspection only.",
    )
    schema = json.loads(
        (ROOT / "schemas" / "smoke_gate.schema.json").read_text(encoding="utf-8")
    )

    validate(instance=gate.to_dict(), schema=schema)


def test_s0_resolves_eight_unique_factor_isolated_conditions() -> None:
    bundle = _bundle()

    assert bundle.passed
    assert len(bundle.resolved_conditions) == 8
    assert [row.condition_id for row in bundle.resolved_conditions] == [
        "c000",
        "c001",
        "c010",
        "c011",
        "c100",
        "c101",
        "c110",
        "c111",
    ]
    assert len({row.config_sha256 for row in bundle.resolved_conditions}) == 8
    assert len({row.prompt_sha256 for row in bundle.resolved_conditions}) == 2
    assert all(
        row.trace_level == "mandatory_scientific" for row in bundle.resolved_conditions
    )
    gate = next(item for item in bundle.gates if item.gate_id == "s0_factor_isolation")
    assert gate.passed
    assert gate.observed == {"conditions": 8, "single_factor_edges": 12}


def test_s0_reserves_four_models_without_claiming_s1_evidence() -> None:
    bundle = _bundle()
    model_preflight = bundle.model_preflight

    assert model_preflight["artifact_type"] == "model_preflight_v1"
    assert model_preflight["status"] == "reserved_s0"
    assert model_preflight["probe_count"] == 0
    assert len(model_preflight["model_bindings"]) == 4
    assert [item["model_slot"] for item in model_preflight["model_bindings"]] == [
        "M1",
        "M2",
        "M3",
        "M4",
    ]
    assert all(
        item["model_digest"] is None for item in model_preflight["model_bindings"]
    )
    assert all(
        item["probe_status"] == "reserved_for_s1"
        for item in model_preflight["model_bindings"]
    )


def test_model_requests_reject_missing_tags_and_aliases() -> None:
    missing_tag = dict(DEFAULT_MODEL_REQUESTS)
    missing_tag["M1"] = ""
    with pytest.raises(ValueError, match="canonical model tag"):
        _bundle(model_requests=missing_tag)

    alias = dict(DEFAULT_MODEL_REQUESTS)
    alias["M1"] = "qwen3:latest"
    with pytest.raises(ValueError, match="alias"):
        _bundle(model_requests=alias)


def test_unrecorded_dirty_hash_inputs_block_s0_and_cannot_be_written(
    tmp_path: Path,
) -> None:
    bundle = _bundle(source_state=_source_state(dirty=True, recorded=False))

    assert not bundle.passed
    gate = next(item for item in bundle.gates if item.gate_id == "s0_source_state")
    assert not gate.passed
    with pytest.raises(ValueError, match="blocked"):
        write_s0_artifacts(bundle, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_recorded_dirty_patch_is_auditable_not_silently_clean() -> None:
    bundle = _bundle(source_state=_source_state(dirty=True, recorded=True))

    assert bundle.passed
    source = bundle.to_dict()["source_state"]
    assert source["working_tree_clean"] is False
    assert source["dirty_patch_sha256"] == SHA_A
    assert source["dirty_paths"] == ["dilu/runtime/example.py"]


def test_secret_like_keys_and_absolute_paths_are_rejected() -> None:
    with pytest.raises(ValueError, match="secret-like"):
        reject_secret_like_keys({"nested": {"api_key": "not-allowed"}})
    with pytest.raises(ValueError, match="absolute local path"):
        reject_secret_like_keys({"workspace": "C:/Users/person/project"})


def test_static_environment_is_redacted_and_defers_ollama_probe() -> None:
    inventory = collect_static_environment(ollama_version=None)
    payload = inventory.to_dict()

    assert payload["artifact_type"] == "environment_inventory_v1"
    assert payload["ollama"] == {
        "version": None,
        "status": "deferred_to_s1",
    }
    assert "cwd" not in payload
    assert "username" not in payload
    reject_secret_like_keys(payload)


def test_git_source_state_records_dirty_inputs_without_local_paths() -> None:
    source_state = collect_git_source_state(ROOT)
    payload = source_state.to_dict()

    assert len(payload["revision"]) == 40
    assert all(not Path(path).is_absolute() for path in payload["dirty_paths"])
    if payload["dirty_paths"]:
        assert payload["dirty_patch_sha256"].startswith("sha256:")
    reject_secret_like_keys(payload)


def test_s0_writes_schema_valid_artifacts_with_exact_rows(tmp_path: Path) -> None:
    bundle = _bundle()

    artifacts = write_s0_artifacts(bundle, tmp_path)

    assert set(artifacts) == {
        "resolved_conditions.csv",
        "model_preflight.json",
        "environment_inventory.json",
        "s0_gates.json",
        "s0_preflight.json",
        "S0_MANIFEST.json",
    }
    with (tmp_path / "resolved_conditions.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert len({row["condition_id"] for row in rows}) == 8

    artifact_schema = json.loads(
        (ROOT / "schemas" / "iclr2027" / "smoke_artifacts.schema.json").read_text(
            encoding="utf-8"
        )
    )
    for filename in (
        "model_preflight.json",
        "environment_inventory.json",
        "s0_gates.json",
        "s0_preflight.json",
        "S0_MANIFEST.json",
    ):
        payload = json.loads((tmp_path / filename).read_text(encoding="utf-8"))
        validate(instance=payload, schema=artifact_schema)
    manifest = json.loads((tmp_path / "S0_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["model_calls"] == 0
    assert manifest["simulator_episodes"] == 0
    assert manifest["source_state_sha256"].startswith("sha256:")
    assert len(manifest["artifacts"]) == 5


def test_smoke_artifact_schema_rejects_unknown_fields() -> None:
    schema = json.loads(
        (ROOT / "schemas" / "iclr2027" / "smoke_artifacts.schema.json").read_text(
            encoding="utf-8"
        )
    )
    payload = _bundle().model_preflight | {"unexpected": True}

    with pytest.raises(ValidationError):
        validate(instance=payload, schema=schema)


def test_s0_artifacts_refuse_destructive_overwrite(tmp_path: Path) -> None:
    bundle = _bundle()
    write_s0_artifacts(bundle, tmp_path)
    original = (tmp_path / "s0_preflight.json").read_bytes()

    with pytest.raises(FileExistsError, match="already exist"):
        write_s0_artifacts(bundle, tmp_path)

    assert (tmp_path / "s0_preflight.json").read_bytes() == original


def test_s0_gate_set_is_complete_and_uses_zero_execution_budget() -> None:
    bundle = _bundle()

    assert {gate.gate_id for gate in bundle.gates} == {
        "s0_science_lock",
        "s0_factor_isolation",
        "s0_prompt_config_hashes",
        "s0_trace_contract",
        "s0_source_state",
        "s0_environment_inventory",
        "s0_model_requests",
        "s0_zero_execution",
    }
    zero = next(item for item in bundle.gates if item.gate_id == "s0_zero_execution")
    assert zero.observed == {"direct_model_calls": 0, "simulator_episodes": 0}
    assert zero.passed

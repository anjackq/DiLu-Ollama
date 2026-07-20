from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import validate

from dilu.runtime.path_utils import read_jsonl, write_jsonl_atomic
from dilu.runtime.protocol_locks import (
    ArtifactReference,
    build_frozen_protocol,
    build_runtime_protocol_lock,
    build_scientific_protocol_lock,
    canonical_json_bytes,
    document_sha256,
    verify_artifact_reference,
    verify_frozen_dependencies,
    verify_lock_document,
    verify_runtime_dependencies,
)


SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64


def _science_spec() -> dict[str, object]:
    return {
        "protocol_id": "iclr2027_v1",
        "model_slots": ["M1", "M2", "M3", "M4"],
        "endpoint_registry": {"strict_validity": {"direction": "higher"}},
        "composite_gates": [
            {"gate_id": f"H{hypothesis}-M{model}", "components": ["a", "b"]}
            for hypothesis in range(1, 4)
            for model in range(1, 5)
        ],
    }


def _preflight() -> dict[str, object]:
    return {
        "artifact_type": "model_preflight_v1",
        "status": "passed",
        "probe_count": 20,
        "model_bindings": [
            {
                "model_slot": f"M{index}",
                "model_tag": f"model-{index}:tag",
                "model_digest": "sha256:" + str(index) * 64,
                "probe_count": 5,
            }
            for index in range(1, 5)
        ],
        "runtime_constants_sha256": SHA_A,
        "trace_schema_sha256": SHA_B,
        "fingerprints": {
            "prompt_sha256": SHA_A,
            "config_sha256": SHA_B,
            "transport_sha256": SHA_A,
            "benchmark_sha256": SHA_B,
            "test_fingerprint_sha256": SHA_A,
        },
    }


def test_canonical_json_is_order_independent_and_rejects_nonfinite() -> None:
    left = {"z": [3, 2, 1], "a": {"y": 2, "x": 1}}
    right = {"a": {"x": 1, "y": 2}, "z": [3, 2, 1]}

    assert canonical_json_bytes(left) == canonical_json_bytes(right)
    assert document_sha256(left) == document_sha256(right)
    with pytest.raises(ValueError, match="finite"):
        canonical_json_bytes({"invalid": float("nan")})


def test_jsonl_atomic_round_trip_leaves_no_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "records.jsonl"
    rows = [{"id": 1}, {"id": 2}]

    write_jsonl_atomic(path, rows)

    assert read_jsonl(path) == rows
    assert list(path.parent.glob("*.tmp")) == []


def test_artifact_reference_requires_safe_relative_path_and_exact_bytes(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "artifacts" / "source.json"
    artifact.parent.mkdir()
    artifact.write_bytes(b'{"value":1}')
    reference = ArtifactReference.from_file(
        artifact,
        relative_to=tmp_path,
    )

    assert reference.relative_path == "artifacts/source.json"
    verify_artifact_reference(reference, root=tmp_path)
    artifact.write_bytes(b'{"value":2}')
    with pytest.raises(ValueError, match="checksum"):
        verify_artifact_reference(reference, root=tmp_path)
    with pytest.raises(ValueError, match="relative"):
        ArtifactReference(relative_path="../escape.json", sha256=SHA_A)
    with pytest.raises(ValueError, match="relative"):
        ArtifactReference(relative_path="C:/identity/source.json", sha256=SHA_A)


def test_lock_chain_is_ordered_and_each_document_is_self_verifying() -> None:
    science = build_scientific_protocol_lock(
        spec=_science_spec(),
        sensitivity_sha256=SHA_A,
    )
    runtime = build_runtime_protocol_lock(
        science_lock=science,
        preflight=_preflight(),
    )
    frozen = build_frozen_protocol(
        science_lock=science,
        runtime_lock=runtime,
        benchmark_seal={"artifact_type": "stress_v3_seal_v1", "status": "passed"},
        smoke_pass={"artifact_type": "smoke_pass_v1", "status": "passed"},
        run_order=["M1", "M2", "M3", "M4"],
    )

    for document in (science, runtime, frozen):
        verify_lock_document(document)
    assert runtime["science_lock_sha256"] == document_sha256(science)
    assert frozen["science_lock_sha256"] == document_sha256(science)
    assert frozen["runtime_lock_sha256"] == document_sha256(runtime)
    assert frozen["contrast_ids"] == [
        f"H{hypothesis}-M{model}" for hypothesis in range(1, 4) for model in range(1, 5)
    ]


def test_lock_order_and_dependency_drift_fail_closed() -> None:
    with pytest.raises(ValueError, match="scientific protocol lock"):
        build_runtime_protocol_lock(
            science_lock={"artifact_type": "draft"},
            preflight=_preflight(),
        )

    science = build_scientific_protocol_lock(
        spec=_science_spec(),
        sensitivity_sha256=SHA_A,
    )
    runtime = build_runtime_protocol_lock(
        science_lock=science,
        preflight=_preflight(),
    )
    drifted = json.loads(json.dumps(runtime))
    drifted["model_bindings"][0]["model_tag"] = "changed:tag"
    with pytest.raises(ValueError, match="content hash"):
        verify_lock_document(drifted)

    with pytest.raises(ValueError, match="existing contrast"):
        build_frozen_protocol(
            science_lock=science,
            runtime_lock=runtime,
            benchmark_seal={"artifact_type": "stress_v3_seal_v1", "status": "passed"},
            smoke_pass={"artifact_type": "smoke_pass_v1", "status": "passed"},
            run_order=["M1", "M2", "M3", "M4"],
            requested_contrast_ids=["H1-M1", "POST_HOC"],
        )


def test_file_verification_rejects_duplicate_json_fields(tmp_path: Path) -> None:
    path = tmp_path / "SCIENTIFIC_PROTOCOL_LOCK.json"
    path.write_text(
        '{"artifact_type":"scientific_protocol_lock_v1",'
        '"artifact_type":"scientific_protocol_lock_v1",'
        f'"content_sha256":"{SHA_A}"}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate JSON field"):
        verify_lock_document(path)


def test_self_hashed_but_schema_incomplete_lock_is_rejected() -> None:
    body = {
        "artifact_type": "scientific_protocol_lock_v1",
        "schema_version": 1,
    }
    incomplete = {**body, "content_sha256": document_sha256(body)}

    with pytest.raises(ValueError, match="schema"):
        verify_lock_document(incomplete)


def test_runtime_lock_requires_complete_s1_model_binding() -> None:
    science = build_scientific_protocol_lock(
        spec=_science_spec(),
        sensitivity_sha256=SHA_A,
    )
    incomplete = _preflight()
    incomplete["probe_count"] = 19

    with pytest.raises(ValueError, match="20 probes"):
        build_runtime_protocol_lock(science_lock=science, preflight=incomplete)
    wrong_type = _preflight()
    wrong_type["artifact_type"] = "unverified_preflight"
    with pytest.raises(ValueError, match="model_preflight_v1"):
        build_runtime_protocol_lock(science_lock=science, preflight=wrong_type)


def test_final_freeze_requires_typed_seal_and_smoke_artifacts() -> None:
    science = build_scientific_protocol_lock(
        spec=_science_spec(), sensitivity_sha256=SHA_A
    )
    runtime = build_runtime_protocol_lock(science_lock=science, preflight=_preflight())
    with pytest.raises(ValueError, match="stress_v3_seal_v1"):
        build_frozen_protocol(
            science_lock=science,
            runtime_lock=runtime,
            benchmark_seal={"artifact_type": "draft", "status": "passed"},
            smoke_pass={"artifact_type": "smoke_pass_v1", "status": "passed"},
            run_order=["M1", "M2", "M3", "M4"],
        )
    with pytest.raises(ValueError, match="smoke_pass_v1"):
        build_frozen_protocol(
            science_lock=science,
            runtime_lock=runtime,
            benchmark_seal={"artifact_type": "stress_v3_seal_v1", "status": "passed"},
            smoke_pass={"artifact_type": "draft", "status": "passed"},
            run_order=["M1", "M2", "M3", "M4"],
        )


def test_dependency_verification_rejects_every_claim_bearing_drift() -> None:
    science = build_scientific_protocol_lock(
        spec=_science_spec(),
        sensitivity_sha256=SHA_A,
    )
    preflight = _preflight()
    runtime = build_runtime_protocol_lock(
        science_lock=science,
        preflight=preflight,
    )

    verify_runtime_dependencies(runtime, science_lock=science, preflight=preflight)
    for field in (
        "prompt_sha256",
        "config_sha256",
        "transport_sha256",
        "benchmark_sha256",
        "test_fingerprint_sha256",
    ):
        drifted = json.loads(json.dumps(preflight))
        drifted["fingerprints"][field] = (
            SHA_B if drifted["fingerprints"][field] == SHA_A else SHA_A
        )
        with pytest.raises(ValueError, match="preflight"):
            verify_runtime_dependencies(
                runtime, science_lock=science, preflight=drifted
            )
    drifted_model = json.loads(json.dumps(preflight))
    drifted_model["model_bindings"][0]["model_tag"] = "different:tag"
    with pytest.raises(ValueError, match="preflight"):
        verify_runtime_dependencies(
            runtime, science_lock=science, preflight=drifted_model
        )


def test_final_dependency_verification_rejects_seal_or_smoke_drift() -> None:
    science = build_scientific_protocol_lock(
        spec=_science_spec(), sensitivity_sha256=SHA_A
    )
    preflight = _preflight()
    runtime = build_runtime_protocol_lock(science_lock=science, preflight=preflight)
    seal = {"artifact_type": "stress_v3_seal_v1", "status": "passed"}
    smoke = {"artifact_type": "smoke_pass_v1", "status": "passed"}
    frozen = build_frozen_protocol(
        science_lock=science,
        runtime_lock=runtime,
        benchmark_seal=seal,
        smoke_pass=smoke,
        run_order=["M1", "M2", "M3", "M4"],
    )

    verify_frozen_dependencies(
        frozen,
        science_lock=science,
        runtime_lock=runtime,
        benchmark_seal=seal,
        smoke_pass=smoke,
    )
    with pytest.raises(ValueError, match="benchmark seal"):
        verify_frozen_dependencies(
            frozen,
            science_lock=science,
            runtime_lock=runtime,
            benchmark_seal={**seal, "suite_version": "drifted"},
            smoke_pass=smoke,
        )


def test_generated_locks_validate_against_repository_schemas() -> None:
    root = Path(__file__).resolve().parents[1]
    science = build_scientific_protocol_lock(
        spec=_science_spec(), sensitivity_sha256=SHA_A
    )
    runtime = build_runtime_protocol_lock(science_lock=science, preflight=_preflight())
    frozen = build_frozen_protocol(
        science_lock=science,
        runtime_lock=runtime,
        benchmark_seal={"artifact_type": "stress_v3_seal_v1", "status": "passed"},
        smoke_pass={"artifact_type": "smoke_pass_v1", "status": "passed"},
        run_order=["M1", "M2", "M3", "M4"],
    )

    for filename, document in (
        ("scientific_protocol_lock.schema.json", science),
        ("runtime_protocol_lock.schema.json", runtime),
        ("protocol_frozen.schema.json", frozen),
    ):
        schema = json.loads(
            (root / "schemas" / "iclr2027" / filename).read_text(encoding="utf-8")
        )
        validate(instance=document, schema=schema)

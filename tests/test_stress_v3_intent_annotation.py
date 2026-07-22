from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from dilu.runtime.protocol_locks import document_sha256
from dilu.runtime.stress_v3.intent_annotation import (
    INTENT_LABELS,
    build_blinded_annotation_batch,
    ingest_blinded_annotations,
    semantic_label_correct,
    verify_annotation_result,
)


SCHEMA_PATH = (
    Path(__file__).resolve().parents[1]
    / "schemas"
    / "iclr2027"
    / "stress_v3_annotation.schema.json"
)


def _responses(count: int = 3) -> list[dict[str, object]]:
    return [
        {
            "response_id": f"response-{index:04d}",
            "raw_response": f"free-form intent {index}",
            "is_first_eligible_snapshot": True,
            "model": "secret-model",
            "profile": "secret-profile",
            "case_id": f"secret-case-{index}",
            "outcome": "secret-outcome",
            "score": index / 10,
            "condition": "secret-condition",
            "replicate": index,
        }
        for index in range(count)
    ]


def _labels(
    rows: tuple[dict[str, object], ...],
    *,
    annotator_id: str,
    labels: tuple[str, ...],
) -> list[dict[str, object]]:
    return [
        {
            "artifact_type": "stress_v3_annotator_label_v1",
            "schema_version": 1,
            "annotation_id": row["annotation_id"],
            "label": label,
            "annotator_id": annotator_id,
            "batch_sha256": row["batch_sha256"],
        }
        for row, label in zip(rows, labels, strict=True)
    ]


def test_export_blinds_metadata_and_binds_private_mapping_to_batch() -> None:
    batch = build_blinded_annotation_batch(
        _responses(),
        purpose="smoke_determinism",
        blinding_key=b"unit-test-blinding-key",
    )
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    assert len(batch.public_rows) == 3
    assert batch.private_manifest["purpose"] == "smoke_determinism"
    assert batch.private_manifest["batch_sha256"] == batch.batch_sha256
    assert batch.private_manifest["content_sha256"] == document_sha256(
        {
            key: value
            for key, value in batch.private_manifest.items()
            if key != "content_sha256"
        }
    )
    validator.validate(batch.private_manifest)
    assert {item["response_id"] for item in batch.private_manifest["items"]} == {
        "response-0000",
        "response-0001",
        "response-0002",
    }
    for row in batch.public_rows:
        validator.validate(row)
        assert set(row) == {
            "artifact_type",
            "schema_version",
            "annotation_id",
            "raw_response",
            "batch_sha256",
        }
        serialized = json.dumps(row, sort_keys=True)
        for forbidden in (
            "main_endpoint",
            "smoke_determinism",
            "secret-model",
            "secret-profile",
            "secret-case",
            "secret-outcome",
            "secret-condition",
            "replicate",
            "score",
        ):
            assert forbidden not in serialized


def test_export_rejects_non_first_eligible_and_duplicate_source_records() -> None:
    not_first = _responses(1)
    not_first[0]["is_first_eligible_snapshot"] = False
    with pytest.raises(ValueError, match="first-eligible"):
        build_blinded_annotation_batch(
            not_first,
            purpose="main_endpoint",
            blinding_key=b"unit-test-key",
        )

    duplicate = _responses(2)
    duplicate[1]["response_id"] = duplicate[0]["response_id"]
    with pytest.raises(ValueError, match="duplicate response_id"):
        build_blinded_annotation_batch(
            duplicate,
            purpose="main_endpoint",
            blinding_key=b"unit-test-key",
        )


def test_ingest_keeps_semantics_separate_from_strict_syntax() -> None:
    responses = _responses(2)
    responses[0]["raw_response"] = "I should move into the lane on my left."
    batch = build_blinded_annotation_batch(
        responses,
        purpose="smoke_repeatability",
        blinding_key=b"semantic-test-key",
    )
    response_by_annotation = {
        item["annotation_id"]: item["response_id"]
        for item in batch.private_manifest["items"]
    }
    labels = tuple(
        (
            "LEFT"
            if response_by_annotation[row["annotation_id"]] == "response-0000"
            else "IDLE"
        )
        for row in batch.public_rows
    )
    result = ingest_blinded_annotations(
        batch.public_rows,
        batch.private_manifest,
        _labels(batch.public_rows, annotator_id="annotator-a", labels=labels),
        _labels(batch.public_rows, annotator_id="annotator-b", labels=labels),
        (),
        purpose="smoke_repeatability",
    )

    first = next(
        row for row in result.final_rows if row["response_id"] == "response-0000"
    )
    assert first["final_label"] == "LEFT"
    assert first["annotator_a_id"] == "annotator-a"
    assert first["annotator_b_id"] == "annotator-b"
    assert first["adjudicator_id"] is None
    assert semantic_label_correct("LEFT", {"LEFT"})
    assert not semantic_label_correct("AMBIGUOUS", {"AMBIGUOUS", "LEFT"})
    assert not semantic_label_correct("NONE", {"NONE", "LEFT"})
    assert result.coverage["raw_agreement"] == 1.0


def test_disagreements_require_exact_blinded_adjudication_coverage() -> None:
    batch = build_blinded_annotation_batch(
        _responses(2),
        purpose="smoke_determinism",
        blinding_key=b"adjudication-test-key",
    )
    a_rows = _labels(
        batch.public_rows,
        annotator_id="annotator-a",
        labels=("LEFT", "IDLE"),
    )
    b_rows = _labels(
        batch.public_rows,
        annotator_id="annotator-b",
        labels=("RIGHT", "IDLE"),
    )
    with pytest.raises(ValueError, match="adjudication coverage"):
        ingest_blinded_annotations(
            batch.public_rows,
            batch.private_manifest,
            a_rows,
            b_rows,
            (),
            purpose="smoke_determinism",
        )

    disagreement_id = batch.public_rows[0]["annotation_id"]
    adjudication = (
        {
            "artifact_type": "stress_v3_adjudication_label_v1",
            "schema_version": 1,
            "annotation_id": disagreement_id,
            "label": "LEFT",
            "adjudicator_id": "adjudicator-c",
            "batch_sha256": batch.batch_sha256,
        },
    )
    result = ingest_blinded_annotations(
        batch.public_rows,
        batch.private_manifest,
        a_rows,
        b_rows,
        adjudication,
        purpose="smoke_determinism",
    )

    assert result.coverage["disagreement_count"] == 1
    assert result.coverage["adjudicated_count"] == 1
    assert result.coverage["raw_agreement"] == 0.5
    assert result.coverage["cohens_kappa"] == pytest.approx(1.0 / 3.0)


def test_degenerate_expected_agreement_uses_frozen_na_rule() -> None:
    batch = build_blinded_annotation_batch(
        _responses(3),
        purpose="main_endpoint",
        blinding_key=b"degenerate-test-key",
    )
    all_idle = ("IDLE",) * 3
    result = ingest_blinded_annotations(
        batch.public_rows,
        batch.private_manifest,
        _labels(batch.public_rows, annotator_id="annotator-a", labels=all_idle),
        _labels(batch.public_rows, annotator_id="annotator-b", labels=all_idle),
        (),
        purpose="main_endpoint",
    )

    assert result.coverage["raw_agreement"] == 1.0
    assert result.coverage["cohens_kappa"] == "NA_DEGENERATE"


def test_ingest_rejects_wrong_purpose_batch_and_label_vocabulary() -> None:
    batch = build_blinded_annotation_batch(
        _responses(1),
        purpose="smoke_determinism",
        blinding_key=b"purpose-test-key",
    )
    valid = _labels(
        batch.public_rows,
        annotator_id="annotator-a",
        labels=("LEFT",),
    )
    with pytest.raises(ValueError, match="purpose"):
        ingest_blinded_annotations(
            batch.public_rows,
            batch.private_manifest,
            valid,
            _labels(
                batch.public_rows,
                annotator_id="annotator-b",
                labels=("LEFT",),
            ),
            (),
            purpose="smoke_repeatability",
        )

    with pytest.raises(ValueError, match="independent annotator IDs"):
        ingest_blinded_annotations(
            batch.public_rows,
            batch.private_manifest,
            valid,
            _labels(
                batch.public_rows,
                annotator_id="annotator-a",
                labels=("LEFT",),
            ),
            (),
            purpose="smoke_determinism",
        )

    invalid = [dict(valid[0], label="TURN_AROUND")]
    with pytest.raises(ValueError, match="label"):
        ingest_blinded_annotations(
            batch.public_rows,
            batch.private_manifest,
            invalid,
            _labels(
                batch.public_rows,
                annotator_id="annotator-b",
                labels=("LEFT",),
            ),
            (),
            purpose="smoke_determinism",
        )
    assert INTENT_LABELS == (
        "LEFT",
        "IDLE",
        "RIGHT",
        "FASTER",
        "SLOWER",
        "AMBIGUOUS",
        "NONE",
    )


def test_verification_requires_exact_purpose_count_and_immutable_hashes() -> None:
    batch = build_blinded_annotation_batch(
        _responses(2),
        purpose="smoke_repeatability",
        blinding_key=b"verification-test-key",
    )
    labels = ("FASTER", "SLOWER")
    result = ingest_blinded_annotations(
        batch.public_rows,
        batch.private_manifest,
        _labels(batch.public_rows, annotator_id="annotator-a", labels=labels),
        _labels(batch.public_rows, annotator_id="annotator-b", labels=labels),
        (),
        purpose="smoke_repeatability",
    )

    verified = verify_annotation_result(
        batch.public_rows,
        batch.private_manifest,
        result.final_rows,
        purpose="smoke_repeatability",
        expected_count=2,
    )
    assert verified["status"] == "passed"
    assert verified["coverage"] == "2/2"
    validator = Draft202012Validator(
        json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    )
    validator.validate(verified)
    for row in result.final_rows:
        validator.validate(row)
    with pytest.raises(ValueError, match="expected exactly 48"):
        verify_annotation_result(
            batch.public_rows,
            batch.private_manifest,
            result.final_rows,
            purpose="smoke_repeatability",
        )

    tampered = list(result.final_rows)
    tampered[0] = dict(tampered[0], final_label="RIGHT")
    with pytest.raises(ValueError, match="final-label hash"):
        verify_annotation_result(
            batch.public_rows,
            batch.private_manifest,
            tampered,
            purpose="smoke_repeatability",
            expected_count=2,
        )

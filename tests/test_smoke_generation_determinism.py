from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from dilu.runtime.campaign_schedule import build_smoke_schedule
from dilu.runtime.smoke_stage_plans import (
    build_behavioral_stage_plan,
    build_generation_annotation_batch,
    evaluate_generation_determinism,
    write_generation_determinism_csv,
)
from tests.smoke_stage_support import labels_for, snapshot


def test_s3r_requires_192_blinded_labels_before_64_group_rows(
    tmp_path: Path,
) -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    s3 = tuple(snapshot(item) for item in plan.s3)
    s3r = tuple(snapshot(item, repeat_index=item.repeat_index) for item in plan.s3r)
    batch = build_generation_annotation_batch(
        s3,
        s3r,
        plan=plan,
        blinding_key=b"determinism-test-key",
    )

    assert len(batch.public_rows) == 192
    assert all(
        set(row)
        == {
            "artifact_type",
            "schema_version",
            "annotation_id",
            "raw_response",
            "batch_sha256",
        }
        for row in batch.public_rows
    )
    assert not any(
        token in str(batch.public_rows).lower()
        for token in ("model_slot", "condition_id", "case_id", "outcome", "score")
    )

    labels = labels_for(batch)
    result = evaluate_generation_determinism(
        s3,
        s3r,
        batch=batch,
        final_rows=labels.final_rows,
        plan=plan,
    )
    assert result.status == "passed"
    assert len(result.rows) == 64
    assert result.syntax_agreement_groups == 64
    assert result.semantic_agreement_groups == 64
    assert result.request_provenance_agreement_groups == 64
    path = write_generation_determinism_csv(
        result,
        tmp_path / "generation_determinism.csv",
    )
    assert len(path.read_text(encoding="utf-8").splitlines()) == 65

    with pytest.raises(ValueError, match="192 final labels"):
        evaluate_generation_determinism(
            s3,
            s3r,
            batch=batch,
            final_rows=labels.final_rows[:-1],
            plan=plan,
        )


def test_s3r_semantic_disagreement_blocks_single_generation_design() -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    s3 = tuple(snapshot(item) for item in plan.s3)
    s3r = tuple(snapshot(item, repeat_index=item.repeat_index) for item in plan.s3r)
    batch = build_generation_annotation_batch(
        s3,
        s3r,
        plan=plan,
        blinding_key=b"semantic-drift-key",
    )
    changed_response = s3r[0].response_id
    labels = labels_for(batch, overrides={changed_response: "AMBIGUOUS"})

    result = evaluate_generation_determinism(
        s3,
        s3r,
        batch=batch,
        final_rows=labels.final_rows,
        plan=plan,
    )

    assert result.status == "blocked"
    assert result.semantic_agreement_groups == 63
    assert sum(not row.passed for row in result.rows) == 1


def test_s3r_rejects_annotation_batch_from_different_raw_responses() -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    s3 = tuple(snapshot(item) for item in plan.s3)
    s3r = tuple(snapshot(item, repeat_index=item.repeat_index) for item in plan.s3r)
    altered = list(s3)
    altered[0] = dataclasses.replace(
        altered[0],
        raw_response="Response to user:#### 4",
    )
    mismatched_batch = build_generation_annotation_batch(
        tuple(altered),
        s3r,
        plan=plan,
        blinding_key=b"mismatched-raw-response-key",
    )
    labels = labels_for(mismatched_batch)

    with pytest.raises(ValueError, match="bind the current raw responses"):
        evaluate_generation_determinism(
            s3,
            s3r,
            batch=mismatched_batch,
            final_rows=labels.final_rows,
            plan=plan,
        )


def test_s3r_transport_fault_blocks_even_when_generation_is_repeatable() -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    s3 = tuple(snapshot(item) for item in plan.s3)
    s3r = list(snapshot(item, repeat_index=item.repeat_index) for item in plan.s3r)
    s3r[0] = dataclasses.replace(
        s3r[0],
        transport_status="fault",
        error_class="transport_drift",
    )
    batch = build_generation_annotation_batch(
        s3,
        tuple(s3r),
        plan=plan,
        blinding_key=b"transport-fault-key",
    )
    labels = labels_for(batch)

    result = evaluate_generation_determinism(
        s3,
        tuple(s3r),
        batch=batch,
        final_rows=labels.final_rows,
        plan=plan,
    )

    assert result.status == "blocked"
    assert result.transport_fault_count == 1
    assert result.syntax_agreement_groups == 64
    assert result.semantic_agreement_groups == 64


def test_s3r_request_provenance_drift_blocks_equal_outputs() -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    s3 = tuple(snapshot(item) for item in plan.s3)
    s3r = list(snapshot(item, repeat_index=item.repeat_index) for item in plan.s3r)
    s3r[0] = dataclasses.replace(s3r[0], generation_seed=8)
    batch = build_generation_annotation_batch(
        s3,
        tuple(s3r),
        plan=plan,
        blinding_key=b"request-provenance-key",
    )
    labels = labels_for(batch)

    result = evaluate_generation_determinism(
        s3,
        tuple(s3r),
        batch=batch,
        final_rows=labels.final_rows,
        plan=plan,
    )

    assert result.status == "blocked"
    assert result.request_provenance_agreement_groups == 63


def test_s3r_rejects_structured_identity_drift_behind_valid_work_key() -> None:
    plan = build_behavioral_stage_plan(build_smoke_schedule())
    s3 = tuple(snapshot(item) for item in plan.s3)
    s3r = list(snapshot(item, repeat_index=item.repeat_index) for item in plan.s3r)
    s3r[0] = dataclasses.replace(s3r[0], condition_id="c111")

    with pytest.raises(ValueError, match="coverage drifted"):
        build_generation_annotation_batch(
            s3,
            tuple(s3r),
            plan=plan,
            blinding_key=b"structured-identity-drift-key",
        )

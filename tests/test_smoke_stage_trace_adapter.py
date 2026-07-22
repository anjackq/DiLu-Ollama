from __future__ import annotations

import dataclasses
import copy

import pytest

from dilu.runtime.campaign_schedule import ScheduledWork, WorkKind
from dilu.runtime.smoke_stage_plans import (
    TraceExpectation,
    build_s4_episode_evidence_from_traces,
    build_snapshot_evidence_from_generation,
    build_snapshot_evidence_from_trace,
)
from tests.test_scientific_trace import _record


def _expectation(payload: dict[str, object]) -> TraceExpectation:
    return TraceExpectation(
        campaign_id=str(payload["trace_key"]["campaign_id"]),
        model_digest=str(payload["generation"]["request"]["model_digest"]),
        benchmark_fingerprint=str(payload["context"]["benchmark_fingerprint"]),
        code_revision=str(payload["context"]["code_revision"]),
        simulator_seed=int(payload["context"]["simulator_seed"]),
    )


def test_s4_trace_adapter_uses_validated_production_trace_fields() -> None:
    traces = (_record().to_dict(), _record(1).to_dict())
    work = ScheduledWork(
        work_key="s4:m1:c000:case-001:r1",
        stage_id="S4",
        kind=WorkKind.LLM_SIMULATOR_EPISODE,
        model_slot="M1",
        condition_id="c000",
        case_id="case-001",
        repeat_index=1,
    )

    evidence = build_s4_episode_evidence_from_traces(
        work,
        traces,
        task_outcome="completed",
        behavior_status="valid",
        trace_complete=True,
        expectation=_expectation(traces[0]),
        explicit_load_decision_indexes=frozenset({0}),
    )

    assert evidence.snapshot.raw_response == "Response to user:#### 3"
    assert evidence.snapshot.syntax_status == "strict_valid"
    assert evidence.executed_action_sequence == (3, 3)
    assert evidence.trace_complete
    assert evidence.transport_status == "ok"
    assert evidence.config_sha256 == traces[0]["config_sha256"]
    assert evidence.trace_contract_sha256 == traces[0]["schema_sha256"]
    assert evidence.latency_samples[0].is_cold_start


def test_s4_trace_adapter_rejects_missing_or_misordered_trace_evidence() -> None:
    work = ScheduledWork(
        work_key="s4:m1:c000:case-001:r1",
        stage_id="S4",
        kind=WorkKind.LLM_SIMULATOR_EPISODE,
        model_slot="M1",
        condition_id="c000",
        case_id="case-001",
        repeat_index=1,
    )

    with pytest.raises(ValueError, match="ordered from zero"):
        build_s4_episode_evidence_from_traces(
            work,
            (_record(1).to_dict(),),
            task_outcome="completed",
            behavior_status="valid",
            trace_complete=True,
            expectation=_expectation(_record(1).to_dict()),
        )


def test_s4_trace_adapter_rejects_cross_campaign_trace_contamination() -> None:
    traces = (_record().to_dict(), _record(1).to_dict())
    contaminated = copy.deepcopy(traces[1])
    contaminated["trace_key"]["campaign_id"] = "campaign-other"
    work = ScheduledWork(
        work_key="s4:m1:c000:case-001:r1",
        stage_id="S4",
        kind=WorkKind.LLM_SIMULATOR_EPISODE,
        model_slot="M1",
        condition_id="c000",
        case_id="case-001",
        repeat_index=1,
    )

    with pytest.raises(ValueError, match="episode attempt|provenance"):
        build_s4_episode_evidence_from_traces(
            work,
            (traces[0], contaminated),
            task_outcome="completed",
            behavior_status="valid",
            trace_complete=True,
            expectation=_expectation(traces[0]),
        )


def test_s3r_direct_generation_adapter_preserves_raw_transport_result() -> None:
    trace = _record().to_dict()
    generation = _record().generation
    source_work = ScheduledWork(
        work_key="s3:m1:c000:case-001",
        stage_id="S3",
        kind=WorkKind.LLM_SIMULATOR_EPISODE,
        model_slot="M1",
        condition_id="c000",
        case_id="case-001",
    )
    source = build_snapshot_evidence_from_trace(
        source_work,
        trace,
        repeat_index=1,
        expectation=_expectation(trace),
    )
    work = ScheduledWork(
        work_key="s3r:m1:c000:case-001:r2",
        stage_id="S3R",
        kind=WorkKind.DIRECT_MODEL_CALL,
        model_slot="M1",
        condition_id="c000",
        case_id="case-001",
        repeat_index=2,
    )

    snapshot_evidence = build_snapshot_evidence_from_generation(
        work,
        generation,
        source=source,
    )

    assert snapshot_evidence.raw_response == "Response to user:#### 3"
    assert snapshot_evidence.syntax_status == "strict_valid"
    assert snapshot_evidence.repeat_index == 2
    assert generation.request.request_id in snapshot_evidence.response_id


def test_s3r_direct_generation_adapter_rejects_seed_drift() -> None:
    trace = _record().to_dict()
    generation = _record().generation
    source = build_snapshot_evidence_from_trace(
        ScheduledWork(
            work_key="s3:m1:c000:case-001",
            stage_id="S3",
            kind=WorkKind.LLM_SIMULATOR_EPISODE,
            model_slot="M1",
            condition_id="c000",
            case_id="case-001",
        ),
        trace,
        repeat_index=1,
        expectation=_expectation(trace),
    )
    drifted_request = dataclasses.replace(
        generation.request,
        options=dataclasses.replace(
            generation.request.options,
            seed=generation.request.options.seed + 1,
        ),
    )
    drifted_generation = dataclasses.replace(generation, request=drifted_request)

    with pytest.raises(ValueError, match="request drifted"):
        build_snapshot_evidence_from_generation(
            ScheduledWork(
                work_key="s3r:m1:c000:case-001:r2",
                stage_id="S3R",
                kind=WorkKind.DIRECT_MODEL_CALL,
                model_slot="M1",
                condition_id="c000",
                case_id="case-001",
                repeat_index=2,
            ),
            drifted_generation,
            source=source,
        )

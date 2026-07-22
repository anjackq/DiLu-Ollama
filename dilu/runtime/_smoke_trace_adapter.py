from __future__ import annotations

from collections.abc import Mapping, Sequence

from .action_resolution import CANONICAL_ACTION_IDS, resolve_action
from ._scientific_trace_serialization import validate_trace_payload
from ._smoke_stage_models import (
    LatencySample,
    SmokeEpisodeEvidence,
    SmokeSnapshotEvidence,
    TraceExpectation,
)
from .campaign_schedule import ScheduledWork
from .protocol_locks import document_sha256
from .runtime_failures import RuntimeFailureClass
from .scientific_transport_records import GenerationResult


_TRANSPORT_FAILURES = frozenset(
    ("transport_unavailable_before_accept", "transport_drift")
)


def build_s4_episode_evidence_from_traces(
    work: ScheduledWork,
    trace_payloads: Sequence[Mapping[str, object]],
    *,
    task_outcome: str,
    behavior_status: str,
    trace_complete: bool,
    expectation: TraceExpectation,
    explicit_load_decision_indexes: frozenset[int] = frozenset(),
) -> SmokeEpisodeEvidence:
    if work.stage_id != "S4" or work.repeat_index not in {1, 2, 3}:
        raise ValueError("Trace adapter requires one scheduled S4 episode.")
    if not trace_payloads:
        raise ValueError("S4 episode evidence requires at least one decision trace.")
    payloads = tuple(_validated_payload(item) for item in trace_payloads)
    _validate_episode_identity(work, payloads, expectation)
    first = payloads[0]
    fingerprints = {_fingerprint(payload) for payload in payloads}
    if len(fingerprints) != 1:
        raise ValueError("Decision traces drifted within the S4 episode.")
    config_sha256, prompt_sha256, model_digest, transport_sha256, trace_sha256 = next(
        iter(fingerprints)
    )
    errors = tuple(
        str(payload["generation"]["error_class"])
        for payload in payloads
        if payload["generation"]["error_class"] is not None
    )
    transport_status = (
        "fault" if any(item in _TRANSPORT_FAILURES for item in errors) else "ok"
    )
    actions = tuple(_executed_action(payload) for payload in payloads)
    return SmokeEpisodeEvidence(
        snapshot=_snapshot_from_payload(work, first),
        config_sha256=config_sha256,
        prompt_sha256=prompt_sha256,
        model_digest=model_digest,
        transport_sha256=transport_sha256,
        trace_contract_sha256=trace_sha256,
        benchmark_fingerprint=expectation.benchmark_fingerprint,
        code_revision=expectation.code_revision,
        generation_seed_master=int(first["context"]["generation_seed_master"]),
        simulator_seed=expectation.simulator_seed,
        campaign_id=expectation.campaign_id,
        episode_attempt_id=str(first["trace_key"]["episode_attempt_id"]),
        decision_request_sha256=tuple(
            _request_sha256(payload["generation"]["request"]) for payload in payloads
        ),
        trace_complete=trace_complete,
        transport_status=transport_status,
        error_class="|".join(sorted(set(errors))) if errors else None,
        executed_action_sequence=actions,
        task_outcome=task_outcome,
        latency_samples=tuple(
            _latency_sample(
                payload,
                explicit_load=(
                    int(payload["trace_key"]["decision_index"])
                    in explicit_load_decision_indexes
                ),
            )
            for payload in payloads
        ),
        behavior_status=behavior_status,
    )


def build_snapshot_evidence_from_trace(
    work: ScheduledWork,
    trace_payload: Mapping[str, object],
    *,
    repeat_index: int,
    expectation: TraceExpectation,
) -> SmokeSnapshotEvidence:
    payload = _validated_payload(trace_payload)
    if int(payload["trace_key"]["decision_index"]) != 0:
        raise ValueError("Snapshot evidence must use decision index zero.")
    if work.stage_id not in {"S3", "S3R"}:
        raise ValueError("Snapshot trace adapter accepts S3 or S3R work only.")
    _validate_trace_identity(work, payload, expectation)
    return _snapshot_from_payload(work, payload, repeat_index=repeat_index)


def build_snapshot_evidence_from_generation(
    work: ScheduledWork,
    generation: GenerationResult,
    *,
    source: SmokeSnapshotEvidence,
) -> SmokeSnapshotEvidence:
    if work.stage_id != "S3R" or work.repeat_index not in {2, 3}:
        raise ValueError(
            "Direct generation adapter requires scheduled S3R replay work."
        )
    if not isinstance(generation, GenerationResult):
        raise ValueError("generation must be a typed GenerationResult.")
    raw_response = generation.contract_text or generation.raw_response or ""
    resolution = resolve_action(
        raw_response,
        available_action_ids=CANONICAL_ACTION_IDS,
        timed_out=generation.error_class is RuntimeFailureClass.GENERATION_TIMEOUT,
    )
    request_sha256 = _generation_request_sha256(generation)
    if (
        work.model_slot != source.model_slot
        or work.condition_id != source.condition_id
        or work.case_id != source.case_id
        or generation.request.model_digest != source.model_digest
        or generation.request.options.seed != source.generation_seed
        or request_sha256 != source.request_sha256
    ):
        raise ValueError("S3R replay request drifted from its archived S3 source.")
    return SmokeSnapshotEvidence(
        response_id=f"{work.work_key}:{generation.request.request_id}",
        work_key=work.work_key,
        stage_id=work.stage_id,
        model_slot=str(work.model_slot),
        condition_id=str(work.condition_id),
        case_id=str(work.case_id),
        repeat_index=int(work.repeat_index),
        raw_response=raw_response,
        syntax_status=resolution.syntax_status.value,
        request_sha256=request_sha256,
        model_digest=generation.request.model_digest,
        generation_seed=generation.request.options.seed,
        benchmark_fingerprint=source.benchmark_fingerprint,
        code_revision=source.code_revision,
        transport_status=(
            "fault"
            if generation.error_class is not None
            and generation.error_class.value in _TRANSPORT_FAILURES
            else "ok"
        ),
        error_class=(
            None if generation.error_class is None else generation.error_class.value
        ),
    )


def _validated_payload(value: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("Decision trace payload must be a mapping.")
    payload = dict(value)
    validate_trace_payload(payload)
    return payload


def _validate_episode_identity(
    work: ScheduledWork,
    payloads: Sequence[dict[str, object]],
    expectation: TraceExpectation,
) -> None:
    keys = [payload["trace_key"] for payload in payloads]
    decision_indexes = [int(key["decision_index"]) for key in keys]
    if decision_indexes != list(range(len(payloads))):
        raise ValueError("S4 decision traces must be complete and ordered from zero.")
    for key in keys:
        if (
            key["condition_id"] != work.condition_id
            or key["case_id"] != work.case_id
            or int(key["replicate_id"]) != expectation.runtime_replicate_id
        ):
            raise ValueError("S4 trace identity drifted from scheduled work.")
    ownership = {
        (str(key["campaign_id"]), str(key["episode_attempt_id"])) for key in keys
    }
    if len(ownership) != 1 or next(iter(ownership))[0] != expectation.campaign_id:
        raise ValueError("S4 traces span more than one episode attempt.")
    for payload in payloads:
        _validate_trace_identity(work, payload, expectation)


def _validate_trace_identity(
    work: ScheduledWork,
    payload: dict[str, object],
    expectation: TraceExpectation,
) -> None:
    key = payload["trace_key"]
    context = payload["context"]
    request = payload["generation"]["request"]
    if (
        key["campaign_id"] != expectation.campaign_id
        or key["condition_id"] != work.condition_id
        or key["case_id"] != work.case_id
        or int(key["replicate_id"]) != expectation.runtime_replicate_id
        or request["model_digest"] != expectation.model_digest
        or context["benchmark_fingerprint"] != expectation.benchmark_fingerprint
        or context["code_revision"] != expectation.code_revision
        or int(context["simulator_seed"]) != expectation.simulator_seed
    ):
        raise ValueError("Trace provenance drifted from the scheduled expectation.")


def _snapshot_from_payload(
    work: ScheduledWork,
    payload: dict[str, object],
    *,
    repeat_index: int | None = None,
) -> SmokeSnapshotEvidence:
    key = payload["trace_key"]
    if key["condition_id"] != work.condition_id or key["case_id"] != work.case_id:
        raise ValueError("Snapshot trace identity drifted from scheduled work.")
    generation = payload["generation"]
    resolution = payload["action_resolution"]
    raw_response = generation["contract_text"] or generation["raw_output"] or ""
    syntax_status = (
        str(resolution["syntax_status"])
        if resolution is not None
        else _blocked_syntax_status(generation["error_class"], raw_response)
    )
    request_id = str(generation["request"]["request_id"])
    error_class = generation["error_class"]
    return SmokeSnapshotEvidence(
        response_id=f"{work.work_key}:{request_id}",
        work_key=work.work_key,
        stage_id=work.stage_id,
        model_slot=str(work.model_slot),
        condition_id=str(work.condition_id),
        case_id=str(work.case_id),
        repeat_index=(int(work.repeat_index) if repeat_index is None else repeat_index),
        raw_response=str(raw_response),
        syntax_status=syntax_status,
        request_sha256=_request_sha256(generation["request"]),
        model_digest=str(generation["request"]["model_digest"]),
        generation_seed=int(generation["request"]["options"]["seed"]),
        benchmark_fingerprint=str(payload["context"]["benchmark_fingerprint"]),
        code_revision=str(payload["context"]["code_revision"]),
        transport_status=("fault" if error_class in _TRANSPORT_FAILURES else "ok"),
        error_class=None if error_class is None else str(error_class),
    )


def _fingerprint(payload: dict[str, object]) -> tuple[str, str, str, str, str]:
    generation = payload["generation"]
    return (
        str(payload["config_sha256"]),
        str(payload["prompt"]["prompt_sha256"]),
        str(generation["request"]["model_digest"]),
        str(generation["transport_evidence"]["capability_snapshot_sha256"]),
        str(payload["schema_sha256"]),
    )


def _request_sha256(request: Mapping[str, object]) -> str:
    canonical = dict(request)
    canonical.pop("request_id", None)
    return document_sha256(canonical)


def _generation_request_sha256(generation: GenerationResult) -> str:
    request = generation.request
    return _request_sha256(
        {
            "request_id": request.request_id,
            "model_tag": request.model_tag,
            "model_digest": request.model_digest,
            "native_endpoint": request.native_endpoint,
            "messages": [
                {"role": role, "content": content} for role, content in request.messages
            ],
            "options": request.options.to_payload(),
            "output_enforcement": request.output_enforcement.value,
            "think_mode": request.think_mode.value,
            "timeout_sec": float(request.timeout_sec),
        }
    )


def _executed_action(payload: dict[str, object]) -> int:
    stack = payload["shield_stack"]
    if stack is None:
        raise ValueError("S4 trace lacks an executed shield-stack action.")
    return int(stack["executed_action_id"])


def _latency_sample(
    payload: dict[str, object],
    *,
    explicit_load: bool,
) -> LatencySample:
    timing = payload["generation"]["backend_timing"]
    load_duration = None if timing is None else int(timing["load_duration_ns"])
    return LatencySample(
        latency_ms=float(payload["decision_latency_ms"]),
        explicit_load_boundary=explicit_load,
        backend_load_duration_ns=load_duration,
    )


def _blocked_syntax_status(error_class: object, raw_response: str) -> str:
    if error_class == "generation_timeout":
        return "timeout"
    if error_class == "model_empty_output" or not raw_response.strip():
        return "empty"
    return "invalid"


__all__ = [
    "build_s4_episode_evidence_from_traces",
    "build_snapshot_evidence_from_generation",
    "build_snapshot_evidence_from_trace",
]

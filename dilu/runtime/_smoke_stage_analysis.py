from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence

from ._smoke_stage_models import (
    BehavioralStagePlan,
    GenerationDeterminismResult,
    GenerationDeterminismRow,
    RepeatabilityBehaviorRow,
    RepeatabilityLatencyRow,
    RuntimeRepeatabilityResult,
    SmokeEpisodeEvidence,
    SmokeSnapshotEvidence,
)
from .protocol_locks import document_sha256
from .stress_v3.intent_annotation import (
    BlindedAnnotationBatch,
    verify_annotation_result,
)


def evaluate_generation_determinism(
    s3: Sequence[SmokeSnapshotEvidence],
    s3r: Sequence[SmokeSnapshotEvidence],
    *,
    batch: BlindedAnnotationBatch,
    final_rows: Sequence[Mapping[str, object]],
    plan: BehavioralStagePlan,
) -> GenerationDeterminismResult:
    _validate_generation_sources(s3, s3r, plan)
    _require_annotation_binding((*s3, *s3r), batch)
    coverage = verify_annotation_result(
        batch.public_rows,
        batch.private_manifest,
        final_rows,
        purpose="smoke_determinism",
    )
    labels = {str(row["response_id"]): str(row["final_label"]) for row in final_rows}
    groups: dict[tuple[str, str, str], list[SmokeSnapshotEvidence]] = defaultdict(list)
    for response in (*s3, *s3r):
        groups[response.group_key].append(response)
    if len(groups) != 64:
        raise ValueError("S3R evidence must resolve to exactly 64 request groups.")
    rows = []
    for key in sorted(groups):
        responses = tuple(sorted(groups[key], key=lambda item: item.repeat_index))
        if tuple(item.repeat_index for item in responses) != (1, 2, 3):
            raise ValueError("Every S3R request group requires repeats 1, 2, and 3.")
        semantic_labels = tuple(labels[item.response_id] for item in responses)
        syntax_statuses = tuple(item.syntax_status for item in responses)
        transport_statuses = tuple(item.transport_status for item in responses)
        request_provenance = {
            (
                item.request_sha256,
                item.model_digest,
                item.generation_seed,
                item.benchmark_fingerprint,
                item.code_revision,
            )
            for item in responses
        }
        rows.append(
            GenerationDeterminismRow(
                model_slot=key[0],
                condition_id=key[1],
                case_id=key[2],
                response_ids=tuple(item.response_id for item in responses),  # type: ignore[arg-type]
                syntax_statuses=syntax_statuses,  # type: ignore[arg-type]
                semantic_labels=semantic_labels,  # type: ignore[arg-type]
                transport_statuses=transport_statuses,  # type: ignore[arg-type]
                syntax_agreement=len(set(syntax_statuses)) == 1,
                semantic_agreement=len(set(semantic_labels)) == 1,
                request_provenance_agreement=len(request_provenance) == 1,
                transport_ok=all(item == "ok" for item in transport_statuses),
                errors_classified=all(
                    item.error_class != "unclassified" for item in responses
                ),
            )
        )
    result_rows = tuple(rows)
    syntax_count = sum(row.syntax_agreement for row in result_rows)
    semantic_count = sum(row.semantic_agreement for row in result_rows)
    provenance_count = sum(row.request_provenance_agreement for row in result_rows)
    transport_faults = sum(not row.transport_ok for row in result_rows)
    unclassified = sum(not row.errors_classified for row in result_rows)
    return GenerationDeterminismResult(
        status=(
            "passed"
            if syntax_count == semantic_count == provenance_count == 64
            and transport_faults == unclassified == 0
            else "blocked"
        ),
        rows=result_rows,
        syntax_agreement_groups=syntax_count,
        semantic_agreement_groups=semantic_count,
        request_provenance_agreement_groups=provenance_count,
        transport_fault_count=transport_faults,
        unclassified_error_count=unclassified,
        annotation_coverage=coverage,
    )


def evaluate_runtime_repeatability(
    episodes: Sequence[SmokeEpisodeEvidence],
    *,
    batch: BlindedAnnotationBatch,
    final_rows: Sequence[Mapping[str, object]],
    plan: BehavioralStagePlan,
) -> RuntimeRepeatabilityResult:
    _validate_repeatability_sources(episodes, plan)
    _require_annotation_binding(tuple(item.snapshot for item in episodes), batch)
    coverage = verify_annotation_result(
        batch.public_rows,
        batch.private_manifest,
        final_rows,
        purpose="smoke_repeatability",
    )
    labels = {str(row["response_id"]): str(row["final_label"]) for row in final_rows}
    grouped: dict[tuple[str, str, str], list[SmokeEpisodeEvidence]] = defaultdict(list)
    endpoint_fingerprints: dict[tuple[str, str], set[tuple[str, ...]]] = defaultdict(
        set
    )
    for episode in episodes:
        grouped[episode.group_key].append(episode)
        endpoint_fingerprints[
            (episode.snapshot.model_slot, episode.snapshot.condition_id)
        ].add(episode.fingerprint)
    behavior_rows = tuple(
        _behavior_row(
            key,
            grouped[key],
            labels,
            endpoint_drift_free=len(endpoint_fingerprints[key[:2]]) == 1,
        )
        for key in sorted(grouped)
    )
    latency_rows = _latency_rows(episodes)
    drift_count = sum(not row.drift_free for row in behavior_rows)
    unclassified = sum(not row.errors_classified for row in behavior_rows)
    syntax_semantic = sum(row.syntax_semantic_agreement for row in behavior_rows)
    action_task = sum(row.action_task_agreement for row in behavior_rows)
    cv_passed = sum(row.cv_passed for row in latency_rows)
    ratio_passed = sum(row.ratio_passed for row in latency_rows)
    reasons = _blocking_reasons(
        behavior_rows,
        latency_rows,
        drift_count=drift_count,
        unclassified=unclassified,
        syntax_semantic=syntax_semantic,
        action_task=action_task,
        cv_passed=cv_passed,
        ratio_passed=ratio_passed,
    )
    return RuntimeRepeatabilityResult(
        status="blocked" if reasons else "passed",
        source_episode_count=len(episodes),
        behavior_rows=behavior_rows,
        latency_rows=latency_rows,
        drift_count=drift_count,
        unclassified_error_count=unclassified,
        syntax_semantic_agreement_groups=syntax_semantic,
        action_task_agreement_groups=action_task,
        latency_cv_pass_groups=cv_passed,
        latency_ratio_pass_groups=ratio_passed,
        annotation_coverage=coverage,
        blocking_reasons=reasons,
    )


def _validate_generation_sources(
    s3: Sequence[SmokeSnapshotEvidence],
    s3r: Sequence[SmokeSnapshotEvidence],
    plan: BehavioralStagePlan,
) -> None:
    if len(s3) != 64 or len(s3r) != 128:
        raise ValueError("S3R requires 64 archived and 128 replay responses.")
    _require_exact_work(s3, plan.s3, stage="S3")
    _require_exact_work(s3r, plan.s3r, stage="S3R")
    if any(item.repeat_index != 1 for item in s3):
        raise ValueError("Archived S3 responses must be replicate one.")
    if len({item.response_id for item in (*s3, *s3r)}) != 192:
        raise ValueError("S3R requires 192 unique raw response identities.")


def _validate_repeatability_sources(
    episodes: Sequence[SmokeEpisodeEvidence],
    plan: BehavioralStagePlan,
) -> None:
    if len(episodes) != 48:
        raise ValueError("S4 requires exactly 48 source episodes.")
    _require_exact_work(
        tuple(item.snapshot for item in episodes),
        plan.s4,
        stage="S4",
    )
    if len({item.snapshot.response_id for item in episodes}) != 48:
        raise ValueError("S4 requires 48 unique first-snapshot response identities.")


def _require_exact_work(
    records: Sequence[SmokeSnapshotEvidence],
    expected: Sequence[object],
    *,
    stage: str,
) -> None:
    expected_identity = {
        item.work_key: (  # type: ignore[attr-defined]
            item.stage_id,  # type: ignore[attr-defined]
            item.model_slot,  # type: ignore[attr-defined]
            item.condition_id,  # type: ignore[attr-defined]
            item.case_id,  # type: ignore[attr-defined]
            item.repeat_index,  # type: ignore[attr-defined]
        )
        for item in expected
    }
    observed_identity = {
        item.work_key: (
            item.stage_id,
            item.model_slot,
            item.condition_id,
            item.case_id,
            item.repeat_index if item.stage_id != "S3" else None,
        )
        for item in records
    }
    if len(observed_identity) != len(records) or observed_identity != expected_identity:
        raise ValueError(f"{stage} work coverage drifted from the frozen schedule.")
    if any(item.stage_id != stage for item in records):
        raise ValueError(f"{stage} evidence contains a stage identity mismatch.")


def _behavior_row(
    key: tuple[str, str, str],
    group: Sequence[SmokeEpisodeEvidence],
    labels: Mapping[str, str],
    *,
    endpoint_drift_free: bool,
) -> RepeatabilityBehaviorRow:
    ordered = tuple(sorted(group, key=lambda item: item.snapshot.repeat_index))
    if tuple(item.snapshot.repeat_index for item in ordered) != (1, 2, 3):
        raise ValueError("Every S4 behavior group requires repeats 1, 2, and 3.")
    syntax = tuple(item.snapshot.syntax_status for item in ordered)
    semantic = tuple(labels[item.snapshot.response_id] for item in ordered)
    actions = tuple(item.executed_action_sequence for item in ordered)
    tasks = tuple(item.task_outcome for item in ordered)
    return RepeatabilityBehaviorRow(
        model_slot=key[0],
        condition_id=key[1],
        case_id=key[2],
        response_ids=tuple(item.snapshot.response_id for item in ordered),  # type: ignore[arg-type]
        syntax_statuses=syntax,  # type: ignore[arg-type]
        semantic_labels=semantic,  # type: ignore[arg-type]
        executed_action_sequences=actions,
        task_outcomes=tasks,  # type: ignore[arg-type]
        behavior_statuses=tuple(item.behavior_status for item in ordered),  # type: ignore[arg-type]
        drift_free=(
            endpoint_drift_free
            and len({item.case_repeat_fingerprint for item in ordered}) == 1
        ),
        traces_complete=all(item.trace_complete for item in ordered),
        transport_ok=all(item.transport_status == "ok" for item in ordered),
        errors_classified=all(item.error_class != "unclassified" for item in ordered),
        syntax_semantic_agreement=len(set(syntax)) == len(set(semantic)) == 1,
        action_task_agreement=len(set(actions)) == len(set(tasks)) == 1,
    )


def _latency_rows(
    episodes: Sequence[SmokeEpisodeEvidence],
) -> tuple[RepeatabilityLatencyRow, ...]:
    groups: dict[tuple[str, str], list[SmokeEpisodeEvidence]] = defaultdict(list)
    for episode in episodes:
        groups[(episode.snapshot.model_slot, episode.snapshot.condition_id)].append(
            episode
        )
    if len(groups) != 4:
        raise ValueError("S4 requires four model/endpoint latency groups.")
    rows = []
    for key in sorted(groups):
        campaign_medians = []
        excluded = 0
        for repeat_index in (1, 2, 3):
            samples = []
            campaign_episodes = [
                item
                for item in groups[key]
                if item.snapshot.repeat_index == repeat_index
            ]
            if len(campaign_episodes) != 4:
                raise ValueError("Each S4 latency campaign requires four cases.")
            for episode in campaign_episodes:
                for sample in episode.latency_samples:
                    if sample.is_cold_start:
                        excluded += 1
                    else:
                        samples.append(float(sample.latency_ms))
            if not samples:
                raise ValueError(
                    "Latency gates require warm samples in every campaign."
                )
            campaign_medians.append(float(statistics.median(samples)))
        mean = statistics.mean(campaign_medians)
        cv = statistics.pstdev(campaign_medians) / mean
        ratio = max(campaign_medians) / min(campaign_medians)
        rows.append(
            RepeatabilityLatencyRow(
                model_slot=key[0],
                condition_id=key[1],
                campaign_medians_ms=tuple(campaign_medians),  # type: ignore[arg-type]
                median_cv=cv,
                max_min_ratio=ratio,
                excluded_cold_samples=excluded,
                cv_passed=cv <= 0.25,
                ratio_passed=ratio <= 2.0,
            )
        )
    return tuple(rows)


def _require_annotation_binding(
    responses: Sequence[SmokeSnapshotEvidence],
    batch: BlindedAnnotationBatch,
) -> None:
    expected = {
        item.response_id: document_sha256(item.raw_response) for item in responses
    }
    observed = {
        str(item["response_id"]): str(item["raw_response_sha256"])
        for item in batch.private_manifest["items"]  # type: ignore[index]
    }
    if observed != expected:
        raise ValueError("Annotation batch does not bind the current raw responses.")


def _blocking_reasons(
    behavior_rows: Sequence[RepeatabilityBehaviorRow],
    latency_rows: Sequence[RepeatabilityLatencyRow],
    *,
    drift_count: int,
    unclassified: int,
    syntax_semantic: int,
    action_task: int,
    cv_passed: int,
    ratio_passed: int,
) -> tuple[str, ...]:
    reasons = []
    if drift_count:
        reasons.append(
            f"configuration/prompt/digest/transport/trace drift in {drift_count}/16 groups"
        )
    missing_traces = sum(not row.traces_complete for row in behavior_rows)
    if missing_traces:
        reasons.append(f"missing trace evidence in {missing_traces}/16 groups")
    transport_faults = sum(not row.transport_ok for row in behavior_rows)
    if transport_faults:
        reasons.append(f"transport faults in {transport_faults}/16 groups")
    if unclassified:
        reasons.append(f"unclassified errors in {unclassified}/16 groups")
    if syntax_semantic != 16:
        reasons.append(f"syntax/semantic agreement passed {syntax_semantic}/16 groups")
    if action_task != 16:
        reasons.append(f"action-sequence/task agreement passed {action_task}/16 groups")
    if cv_passed != 4:
        reasons.append(f"latency median CV passed {cv_passed}/4 groups")
    if ratio_passed != 4:
        reasons.append(f"latency campaign ratio passed {ratio_passed}/4 groups")
    return tuple(reasons)


__all__ = ["evaluate_generation_determinism", "evaluate_runtime_repeatability"]

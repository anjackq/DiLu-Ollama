from __future__ import annotations

from collections.abc import Sequence

from ._smoke_stage_analysis import (
    evaluate_generation_determinism,
    evaluate_runtime_repeatability,
)
from ._smoke_stage_artifacts import (
    write_generation_determinism_csv,
    write_runtime_repeatability_csv,
)
from ._smoke_stage_models import (
    BehavioralStagePlan,
    GenerationDeterminismResult,
    GenerationDeterminismRow,
    LatencySample,
    RepeatabilityBehaviorRow,
    RepeatabilityLatencyRow,
    RuntimeRepeatabilityResult,
    SmokeEpisodeEvidence,
    SmokeSnapshotEvidence,
    TraceExpectation,
)
from ._smoke_trace_adapter import (
    build_s4_episode_evidence_from_traces,
    build_snapshot_evidence_from_generation,
    build_snapshot_evidence_from_trace,
)
from .campaign_schedule import SmokeCampaignSchedule
from .stress_v3.intent_annotation import (
    BlindedAnnotationBatch,
    build_blinded_annotation_batch,
)


def build_behavioral_stage_plan(
    schedule: SmokeCampaignSchedule,
) -> BehavioralStagePlan:
    if not isinstance(schedule, SmokeCampaignSchedule):
        raise ValueError("schedule must be a typed SmokeCampaignSchedule.")
    plan = BehavioralStagePlan(
        s2=schedule.items_for(("S2",)),
        s3=schedule.items_for(("S3",)),
        s3r=schedule.items_for(("S3R",)),
        s4=schedule.items_for(("S4",)),
    )
    _validate_plan(plan)
    return plan


def build_generation_annotation_batch(
    s3: Sequence[SmokeSnapshotEvidence],
    s3r: Sequence[SmokeSnapshotEvidence],
    *,
    plan: BehavioralStagePlan,
    blinding_key: bytes | None = None,
) -> BlindedAnnotationBatch:
    _validate_snapshot_coverage(s3, plan.s3, stage="S3")
    _validate_snapshot_coverage(s3r, plan.s3r, stage="S3R")
    responses = tuple(item.annotation_record() for item in (*s3, *s3r))
    if len(responses) != 192 or len({row["response_id"] for row in responses}) != 192:
        raise ValueError("Determinism annotation requires 192 unique responses.")
    return build_blinded_annotation_batch(
        responses,
        purpose="smoke_determinism",
        blinding_key=blinding_key,
    )


def build_repeatability_annotation_batch(
    episodes: Sequence[SmokeEpisodeEvidence],
    *,
    plan: BehavioralStagePlan,
    blinding_key: bytes | None = None,
) -> BlindedAnnotationBatch:
    snapshots = tuple(item.snapshot for item in episodes)
    _validate_snapshot_coverage(snapshots, plan.s4, stage="S4")
    if len(snapshots) != 48:
        raise ValueError("Repeatability annotation requires 48 source episodes.")
    return build_blinded_annotation_batch(
        tuple(item.annotation_record() for item in snapshots),
        purpose="smoke_repeatability",
        blinding_key=blinding_key,
    )


def _validate_plan(plan: BehavioralStagePlan) -> None:
    if tuple(map(len, (plan.s2, plan.s3, plan.s3r, plan.s4))) != (64, 64, 128, 48):
        raise ValueError("Behavioral smoke stage denominators drifted.")
    if {item.model_slot for item in plan.s2} != {"M1"}:
        raise ValueError("S2 must use only the frozen Qwen 0.6B slot M1.")
    if {item.model_slot for item in plan.s3} != {"M1", "M2", "M3", "M4"}:
        raise ValueError("S3 must cover all four frozen model slots.")
    if {item.repeat_index for item in plan.s3r} != {2, 3}:
        raise ValueError("S3R must contain only replay indices two and three.")
    if {item.model_slot for item in plan.s4} != {"M1", "M2"}:
        raise ValueError("S4 must use model slots M1 and M2.")
    if {item.condition_id for item in plan.s4} != {"c000", "c111"}:
        raise ValueError("S4 must use the two frozen endpoint conditions.")
    all_cases = [
        item.case_id for items in (plan.s2, plan.s3, plan.s4) for item in items
    ]
    if any(
        case_id is None or not case_id.startswith("development_")
        for case_id in all_cases
    ):
        raise ValueError(
            "Behavioral smoke stages may reference development cases only."
        )


def _validate_snapshot_coverage(
    snapshots: Sequence[SmokeSnapshotEvidence],
    expected: Sequence[object],
    *,
    stage: str,
) -> None:
    if any(not isinstance(item, SmokeSnapshotEvidence) for item in snapshots):
        raise ValueError("Snapshot coverage requires typed evidence records.")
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
        for item in snapshots
    }
    if len(snapshots) != len(expected) or observed_identity != expected_identity:
        raise ValueError(f"{stage} snapshot coverage drifted from the schedule.")
    if any(item.stage_id != stage for item in snapshots):
        raise ValueError(f"{stage} snapshot stage identity drifted.")


__all__ = [
    "BehavioralStagePlan",
    "GenerationDeterminismResult",
    "GenerationDeterminismRow",
    "LatencySample",
    "RepeatabilityBehaviorRow",
    "RepeatabilityLatencyRow",
    "RuntimeRepeatabilityResult",
    "SmokeEpisodeEvidence",
    "SmokeSnapshotEvidence",
    "TraceExpectation",
    "build_behavioral_stage_plan",
    "build_generation_annotation_batch",
    "build_repeatability_annotation_batch",
    "build_s4_episode_evidence_from_traces",
    "build_snapshot_evidence_from_generation",
    "build_snapshot_evidence_from_trace",
    "evaluate_generation_determinism",
    "evaluate_runtime_repeatability",
    "write_generation_determinism_csv",
    "write_runtime_repeatability_csv",
]

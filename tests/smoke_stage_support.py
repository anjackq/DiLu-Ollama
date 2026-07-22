from __future__ import annotations

from dilu.runtime.campaign_schedule import ScheduledWork
from dilu.runtime.protocol_locks import document_sha256
from dilu.runtime.smoke_stage_plans import (
    LatencySample,
    SmokeEpisodeEvidence,
    SmokeSnapshotEvidence,
)
from dilu.runtime.stress_v3.intent_annotation import (
    AnnotationIngestResult,
    BlindedAnnotationBatch,
    ingest_blinded_annotations,
)


SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64
_ACTION_LABELS = {0: "LEFT", 1: "IDLE", 2: "RIGHT", 3: "FASTER", 4: "SLOWER"}


def snapshot(
    item: ScheduledWork,
    *,
    repeat_index: int = 1,
) -> SmokeSnapshotEvidence:
    request_identity = "|".join(
        (str(item.model_slot), str(item.condition_id), str(item.case_id))
    )
    action = sum(ord(char) for char in request_identity) % 5
    request_sha256 = document_sha256(
        {"request_identity": request_identity, "decision_index": 0}
    )
    return SmokeSnapshotEvidence(
        response_id=f"response:{item.work_key}:r{repeat_index}",
        work_key=item.work_key,
        stage_id=item.stage_id,
        model_slot=str(item.model_slot),
        condition_id=str(item.condition_id),
        case_id=str(item.case_id),
        repeat_index=repeat_index,
        raw_response=f"Response to user:#### {action}",
        syntax_status="strict_valid",
        request_sha256=request_sha256,
        model_digest=SHA_A,
        generation_seed=7,
        benchmark_fingerprint=SHA_A,
        code_revision="git:fixture",
    )


def episode(item: ScheduledWork) -> SmokeEpisodeEvidence:
    if item.repeat_index is None:
        raise ValueError("Repeatability fixture requires a repeat index.")
    item_snapshot = snapshot(item, repeat_index=item.repeat_index)
    latency = (90.0, 100.0, 110.0)[item.repeat_index - 1]
    action = int(item_snapshot.raw_response[-1])
    request_identity = "|".join(
        (str(item.model_slot), str(item.condition_id), str(item.case_id))
    )
    return SmokeEpisodeEvidence(
        snapshot=item_snapshot,
        config_sha256=SHA_A,
        prompt_sha256=SHA_A,
        model_digest=SHA_A,
        transport_sha256=SHA_A,
        trace_contract_sha256=SHA_A,
        benchmark_fingerprint=SHA_A,
        code_revision="git:fixture",
        generation_seed_master=7,
        simulator_seed=sum(ord(char) for char in str(item.case_id)),
        campaign_id=f"smoke-campaign-r{item.repeat_index}",
        episode_attempt_id=f"attempt:{item.work_key}",
        decision_request_sha256=(
            item_snapshot.request_sha256,
            document_sha256(
                {"request_identity": request_identity, "decision_index": 1}
            ),
        ),
        trace_complete=True,
        transport_status="ok",
        error_class=None,
        executed_action_sequence=(action, action),
        task_outcome="unsafe_passive_failure",
        latency_samples=(LatencySample(latency),),
        behavior_status="invalid_passive_unsafe",
    )


def labels_for(
    batch: BlindedAnnotationBatch,
    *,
    overrides: dict[str, str] | None = None,
) -> AnnotationIngestResult:
    replacements = overrides or {}
    raw_by_annotation = {
        str(row["annotation_id"]): str(row["raw_response"]) for row in batch.public_rows
    }
    response_by_annotation = {
        str(row["annotation_id"]): str(row["response_id"])
        for row in batch.private_manifest["items"]  # type: ignore[index]
    }
    labels = {
        annotation_id: replacements.get(
            response_by_annotation[annotation_id],
            _ACTION_LABELS[int(raw_response[-1])],
        )
        for annotation_id, raw_response in raw_by_annotation.items()
    }

    def annotator_rows(annotator_id: str) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "artifact_type": "stress_v3_annotator_label_v1",
                "schema_version": 1,
                "annotation_id": row["annotation_id"],
                "label": labels[str(row["annotation_id"])],
                "annotator_id": annotator_id,
                "batch_sha256": batch.batch_sha256,
            }
            for row in batch.public_rows
        )

    return ingest_blinded_annotations(
        batch.public_rows,
        batch.private_manifest,
        annotator_rows("annotator-a"),
        annotator_rows("annotator-b"),
        (),
        purpose=str(batch.private_manifest["purpose"]),
    )


__all__ = ["SHA_B", "episode", "labels_for", "snapshot"]

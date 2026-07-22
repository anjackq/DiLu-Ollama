"""Append-only invocation provenance for Stress V3 candidate validation."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from ..protocol_locks import document_sha256
from ._validation_invocation_models import (
    CandidateCampaignInvocation,
    CandidateInvocationResult,
)
from ._validation_io import read_hashed_document, write_json_create_new


def begin_candidate_invocation(
    *,
    root: Path,
    manifest: Mapping[str, object],
    schedule: Sequence[object],
    completed_work_ids: tuple[str, ...],
    completed_references: Mapping[str, Mapping[str, str]],
    max_episodes: int,
) -> CandidateCampaignInvocation:
    schedule_ids = tuple(item.work_id for item in schedule)
    _validate_completed_prefix(schedule_ids, completed_work_ids)
    invocations_root = root / "invocations"
    _validate_cap(max_episodes, len(schedule_ids))
    ordinal, unfinished, _completion_hashes = _load_invocation_ledger(
        root=invocations_root,
        manifest=manifest,
        schedule_ids=schedule_ids,
        completed_work_ids=completed_work_ids,
        completed_references=completed_references,
    )
    if unfinished is not None:
        if max_episodes != unfinished.max_episodes:
            raise ValueError("Candidate invocation max_episodes cap drifted on resume.")
        return unfinished
    pending = schedule_ids[len(completed_work_ids) :]
    _validate_cap(max_episodes, len(pending))
    invocation_id = f"candidate-{ordinal + 1:06d}"
    planned = pending[:max_episodes]
    body: dict[str, object] = {
        "artifact_type": "stress_v3_candidate_invocation_intent_v1",
        "schema_version": 1,
        "invocation_id": invocation_id,
        "authorization_sha256": manifest["authorization_sha256"],
        "source_state_sha256": manifest["source_state_sha256"],
        "runtime_binding_sha256": manifest["runtime_binding_sha256"],
        "schedule_sha256": manifest["schedule_sha256"],
        "max_episodes": max_episodes,
        "completed_before": len(completed_work_ids),
        "planned_work_ids": list(planned),
    }
    document = {**body, "content_sha256": document_sha256(body)}
    write_json_create_new(invocations_root / f"{invocation_id}.intent.json", document)
    return CandidateCampaignInvocation(
        invocation_id=invocation_id,
        max_episodes=max_episodes,
        completed_before=len(completed_work_ids),
        planned_work_ids=planned,
        intent_sha256=str(document["content_sha256"]),
    )


def _load_invocation_ledger(
    *,
    root: Path,
    manifest: Mapping[str, object],
    schedule_ids: tuple[str, ...],
    completed_work_ids: tuple[str, ...],
    completed_references: Mapping[str, Mapping[str, str]],
) -> tuple[int, CandidateCampaignInvocation | None, tuple[str, ...]]:
    intent_paths = sorted(root.glob("candidate-*.intent.json"))
    completion_paths = {
        path.name.removesuffix(".completion.json"): path
        for path in root.glob("candidate-*.completion.json")
    }
    if len(completion_paths) > len(intent_paths):
        raise ValueError("Candidate invocation completion lacks an intent.")
    completed_cursor = 0
    unfinished = None
    completion_hashes: list[str] = []
    for ordinal, intent_path in enumerate(intent_paths, start=1):
        invocation_id = f"candidate-{ordinal:06d}"
        if intent_path.name != f"{invocation_id}.intent.json":
            raise ValueError("Candidate invocation sequence drifted.")
        intent = _load_intent(
            intent_path,
            invocation_id=invocation_id,
            manifest=manifest,
            schedule_ids=schedule_ids,
            completed_before=completed_cursor,
        )
        completion_path = completion_paths.pop(invocation_id, None)
        if completion_path is None:
            if ordinal != len(intent_paths):
                raise ValueError(
                    "Only the latest candidate invocation may be unfinished."
                )
            unfinished = intent
            break
        completion_hashes.append(
            _load_completion(
                completion_path,
                invocation=intent,
                schedule_size=len(schedule_ids),
                completed_references=completed_references,
            )
        )
        completed_cursor += len(intent.planned_work_ids)
    if completion_paths:
        raise ValueError("Candidate invocation completion ownership drifted.")
    expected_prefix = schedule_ids[: len(completed_work_ids)]
    if completed_work_ids != expected_prefix:
        raise ValueError("Candidate completed work is not a frozen schedule prefix.")
    if unfinished is None:
        if len(completed_work_ids) != completed_cursor:
            raise ValueError("Candidate invocation ledger and checkpoint drifted.")
    else:
        progressed = len(completed_work_ids) - completed_cursor
        if progressed < 0 or completed_work_ids[completed_cursor:] != (
            unfinished.planned_work_ids[:progressed]
        ):
            raise ValueError(
                "Unfinished invocation progress drifted from its work set."
            )
    return len(intent_paths), unfinished, tuple(completion_hashes)


def _load_intent(
    path: Path,
    *,
    invocation_id: str,
    manifest: Mapping[str, object],
    schedule_ids: tuple[str, ...],
    completed_before: int,
) -> CandidateCampaignInvocation:
    document = read_hashed_document(path, artifact_name="Candidate invocation intent")
    expected_fields = {
        "artifact_type",
        "schema_version",
        "invocation_id",
        "authorization_sha256",
        "source_state_sha256",
        "runtime_binding_sha256",
        "schedule_sha256",
        "max_episodes",
        "completed_before",
        "planned_work_ids",
        "content_sha256",
    }
    if (
        set(document) != expected_fields
        or document["artifact_type"] != ("stress_v3_candidate_invocation_intent_v1")
        or document["schema_version"] != 1
    ):
        raise ValueError("Candidate invocation intent fields drifted.")
    for field in (
        "authorization_sha256",
        "source_state_sha256",
        "runtime_binding_sha256",
        "schedule_sha256",
    ):
        if document[field] != manifest[field]:
            raise ValueError(f"Candidate invocation {field} binding drifted.")
    max_episodes = document["max_episodes"]
    _validate_cap(max_episodes, len(schedule_ids) - completed_before)
    planned = document["planned_work_ids"]
    expected_planned = schedule_ids[completed_before : completed_before + max_episodes]
    if (
        document["invocation_id"] != invocation_id
        or document["completed_before"] != completed_before
        or not isinstance(planned, list)
        or tuple(planned) != expected_planned
    ):
        raise ValueError("Candidate invocation plan drifted from the frozen schedule.")
    return CandidateCampaignInvocation(
        invocation_id=invocation_id,
        max_episodes=max_episodes,
        completed_before=completed_before,
        planned_work_ids=expected_planned,
        intent_sha256=str(document["content_sha256"]),
    )


def _load_completion(
    path: Path,
    *,
    invocation: CandidateCampaignInvocation,
    schedule_size: int,
    completed_references: Mapping[str, Mapping[str, str]],
) -> str:
    document = read_hashed_document(
        path, artifact_name="Candidate invocation completion"
    )
    expected_fields = {
        "artifact_type",
        "schema_version",
        "invocation_id",
        "intent_sha256",
        "completed_work_ids",
        "episode_artifacts",
        "completed_total",
        "pending_total",
        "content_sha256",
    }
    expected_total = invocation.completed_before + len(invocation.planned_work_ids)
    completed_work_ids = document.get("completed_work_ids")
    if (
        set(document) != expected_fields
        or document["artifact_type"] != "stress_v3_candidate_invocation_completion_v1"
        or document["schema_version"] != 1
        or document["invocation_id"] != invocation.invocation_id
        or document["intent_sha256"] != invocation.intent_sha256
        or not isinstance(completed_work_ids, list)
        or tuple(completed_work_ids) != invocation.planned_work_ids
        or document["completed_total"] != expected_total
        or document["pending_total"] != schedule_size - expected_total
    ):
        raise ValueError("Candidate invocation completion drifted.")
    references = document["episode_artifacts"]
    expected_references = [
        {
            "work_id": work_id,
            "artifact_sha256": completed_references[work_id]["artifact_sha256"],
        }
        for work_id in invocation.planned_work_ids
    ]
    if not isinstance(references, list) or references != expected_references:
        raise ValueError("Candidate invocation episode references drifted.")
    return str(document["content_sha256"])


def finish_candidate_invocation(
    *,
    root: Path,
    invocation: CandidateCampaignInvocation,
    schedule_size: int,
    completed_work_ids: tuple[str, ...],
    completed_references: Mapping[str, Mapping[str, str]],
) -> CandidateInvocationResult:
    if not isinstance(invocation, CandidateCampaignInvocation):
        raise ValueError("Candidate completion requires a typed invocation.")
    expected_total = invocation.completed_before + len(invocation.planned_work_ids)
    if (
        len(completed_work_ids) != expected_total
        or completed_work_ids[invocation.completed_before :]
        != invocation.planned_work_ids
    ):
        raise ValueError("Candidate invocation cannot close before all planned work.")
    references = [
        {
            "work_id": work_id,
            "artifact_sha256": completed_references[work_id]["artifact_sha256"],
        }
        for work_id in invocation.planned_work_ids
    ]
    body: dict[str, object] = {
        "artifact_type": "stress_v3_candidate_invocation_completion_v1",
        "schema_version": 1,
        "invocation_id": invocation.invocation_id,
        "intent_sha256": invocation.intent_sha256,
        "completed_work_ids": list(invocation.planned_work_ids),
        "episode_artifacts": references,
        "completed_total": expected_total,
        "pending_total": schedule_size - expected_total,
    }
    document = {**body, "content_sha256": document_sha256(body)}
    write_json_create_new(
        root / "invocations" / f"{invocation.invocation_id}.completion.json",
        document,
    )
    return CandidateInvocationResult(
        invocation_id=invocation.invocation_id,
        completed_work_ids=invocation.planned_work_ids,
        completed_total=expected_total,
        pending_total=schedule_size - expected_total,
        completion_sha256=str(document["content_sha256"]),
    )


def verify_candidate_invocation(
    *,
    root: Path,
    manifest: Mapping[str, object],
    schedule: Sequence[object],
    invocation: CandidateCampaignInvocation,
) -> CandidateCampaignInvocation:
    if not isinstance(invocation, CandidateCampaignInvocation):
        raise ValueError("Candidate invocation reference must be typed.")
    observed = _load_intent(
        root / "invocations" / f"{invocation.invocation_id}.intent.json",
        invocation_id=invocation.invocation_id,
        manifest=manifest,
        schedule_ids=tuple(item.work_id for item in schedule),
        completed_before=invocation.completed_before,
    )
    if observed != invocation:
        raise ValueError("Candidate invocation intent binding drifted.")
    return observed


def preflight_candidate_invocation_cap(
    *,
    root: Path,
    manifest: Mapping[str, object],
    schedule: Sequence[object],
    completed_work_ids: tuple[str, ...],
    completed_references: Mapping[str, Mapping[str, str]],
    max_episodes: int,
) -> None:
    schedule_ids = tuple(item.work_id for item in schedule)
    _validate_completed_prefix(schedule_ids, completed_work_ids)
    _validate_cap(max_episodes, len(schedule_ids))
    _ordinal, unfinished, _completion_hashes = _load_invocation_ledger(
        root=root / "invocations",
        manifest=manifest,
        schedule_ids=schedule_ids,
        completed_work_ids=completed_work_ids,
        completed_references=completed_references,
    )
    if unfinished is not None:
        if unfinished.max_episodes != max_episodes:
            raise ValueError("Candidate invocation max_episodes cap drifted on resume.")
        return
    _validate_cap(max_episodes, len(schedule_ids) - len(completed_work_ids))


def complete_candidate_invocation_provenance(
    *,
    root: Path,
    manifest: Mapping[str, object],
    schedule: Sequence[object],
    completed_work_ids: tuple[str, ...],
    completed_references: Mapping[str, Mapping[str, str]],
) -> dict[str, object]:
    schedule_ids = tuple(item.work_id for item in schedule)
    if completed_work_ids != schedule_ids:
        raise ValueError("Candidate invocation ledger is incomplete.")
    _ordinal, unfinished, completion_hashes = _load_invocation_ledger(
        root=root / "invocations",
        manifest=manifest,
        schedule_ids=schedule_ids,
        completed_work_ids=completed_work_ids,
        completed_references=completed_references,
    )
    if unfinished is not None or not completion_hashes:
        raise ValueError("Candidate invocation ledger is incomplete.")
    completion_document = {"completion_sha256s": list(completion_hashes)}
    return {
        "campaign_manifest_sha256": manifest["content_sha256"],
        "authorization_sha256": manifest["authorization_sha256"],
        "source_state_sha256": manifest["source_state_sha256"],
        "runtime_binding_sha256": manifest["runtime_binding_sha256"],
        "schedule_sha256": manifest["schedule_sha256"],
        "invocation_completion_sha256s": list(completion_hashes),
        "invocation_ledger_sha256": document_sha256(completion_document),
    }


def _validate_completed_prefix(
    schedule_ids: tuple[str, ...], completed_work_ids: tuple[str, ...]
) -> None:
    if schedule_ids[: len(completed_work_ids)] != completed_work_ids:
        raise ValueError("Candidate completed work is not a frozen schedule prefix.")


def _validate_cap(max_episodes: int, pending: int) -> None:
    if (
        isinstance(max_episodes, bool)
        or not isinstance(max_episodes, int)
        or max_episodes < 1
        or max_episodes > pending
    ):
        raise ValueError("max_episodes must be between 1 and pending episodes.")


__all__ = [
    "CandidateCampaignInvocation",
    "CandidateInvocationResult",
    "begin_candidate_invocation",
    "complete_candidate_invocation_provenance",
    "finish_candidate_invocation",
    "preflight_candidate_invocation_cap",
    "verify_candidate_invocation",
]

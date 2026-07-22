"""Hashed artifact validation for the private candidate campaign store."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from ..path_utils import write_json_atomic
from ..protocol_locks import document_sha256
from ._sealing_recompute import recompute_candidate_outcome
from ._validation_attempts import read_candidate_attempt
from ._validation_io import episode_filename, read_hashed_document
from ._validation_models import CandidateValidationOutcome
from .runtime_cases import RUNTIME_ADAPTER_VERSION
from .validation_campaign import CandidateCampaignPlan


def manifest_document(
    *,
    plan: CandidateCampaignPlan,
    authorization: Mapping[str, object],
    source_state_sha256: str,
    runtime_binding_sha256: str,
) -> dict[str, object]:
    body: dict[str, object] = {
        "artifact_type": "stress_v3_candidate_campaign_manifest_v1",
        "schema_version": 1,
        "phase": "candidate",
        "candidate_episode_budget": 720,
        "science_lock_sha256": plan.science_lock_sha256,
        "candidate_bundle_sha256": plan.candidate_bundle_sha256,
        "schedule_sha256": plan.schedule_sha256,
        "source_state_sha256": source_state_sha256,
        "runtime_binding_sha256": runtime_binding_sha256,
        "authorization_sha256": authorization["content_sha256"],
        "runtime_adapter_version": RUNTIME_ADAPTER_VERSION,
    }
    return {**body, "content_sha256": document_sha256(body)}


def validate_manifest_plan_binding(
    manifest: Mapping[str, object], plan: CandidateCampaignPlan
) -> None:
    expected_fields = {
        "artifact_type",
        "schema_version",
        "phase",
        "candidate_episode_budget",
        "science_lock_sha256",
        "candidate_bundle_sha256",
        "schedule_sha256",
        "source_state_sha256",
        "runtime_binding_sha256",
        "authorization_sha256",
        "runtime_adapter_version",
        "content_sha256",
    }
    if (
        set(manifest) != expected_fields
        or manifest["artifact_type"] != "stress_v3_candidate_campaign_manifest_v1"
        or manifest["schema_version"] != 1
        or manifest["phase"] != "candidate"
        or manifest["candidate_episode_budget"] != len(plan.schedule)
        or manifest["science_lock_sha256"] != plan.science_lock_sha256
        or manifest["candidate_bundle_sha256"] != plan.candidate_bundle_sha256
        or manifest["schedule_sha256"] != plan.schedule_sha256
    ):
        raise ValueError("Candidate campaign manifest drifted from the frozen plan.")


def checkpoint_document(references: list[dict[str, str]]) -> dict[str, object]:
    body: dict[str, object] = {
        "artifact_type": "stress_v3_candidate_checkpoint_v1",
        "schema_version": 1,
        "completed": references,
    }
    return {**body, "content_sha256": document_sha256(body)}


def load_and_reconcile(
    *,
    target: Path,
    plan: CandidateCampaignPlan,
    manifest: Mapping[str, object],
) -> dict[str, dict[str, str]]:
    checkpoint = read_hashed_document(
        target / "CHECKPOINT.json",
        artifact_name="Candidate campaign checkpoint",
    )
    if (
        set(checkpoint)
        != {"artifact_type", "schema_version", "completed", "content_sha256"}
        or checkpoint["artifact_type"] != "stress_v3_candidate_checkpoint_v1"
        or checkpoint["schema_version"] != 1
    ):
        raise ValueError("Candidate campaign checkpoint fields drifted.")
    raw_references = checkpoint["completed"]
    if not isinstance(raw_references, list):
        raise ValueError("Candidate campaign checkpoint entries must be a list.")
    expected_ids = {item.work_id for item in plan.schedule}
    work_by_id = {item.work_id: item for item in plan.schedule}
    checkpoint_by_id = _index_references(raw_references, expected_ids=expected_ids)
    disk_by_id: dict[str, dict[str, str]] = {}
    episodes_root = target / "episodes"
    if not episodes_root.is_dir():
        raise ValueError("Candidate episode directory is missing.")
    if not (target / "invocations").is_dir():
        raise ValueError("Candidate invocation directory is missing.")
    if not (target / "attempts").is_dir():
        raise ValueError("Candidate attempt directory is missing.")
    for path in sorted(episodes_root.glob("*.json")):
        artifact = read_episode_artifact(path)
        work_id = str(artifact["work_id"])
        if work_id not in expected_ids or work_id in disk_by_id:
            raise ValueError("Candidate episode ownership or uniqueness drifted.")
        _verify_episode_invocation_reference(
            target=target,
            manifest=manifest,
            artifact=artifact,
            work_id=work_id,
        )
        episode = artifact["episode"]
        if not isinstance(episode, Mapping):
            raise ValueError("Candidate episode payload drifted.")
        validate_episode(
            work_id,
            episode,
            expected_lineage=episode_lineage(plan, work_by_id[work_id]),
        )
        persisted = CandidateValidationOutcome(**artifact["verified_outcome"])
        recomputed = recompute_candidate_outcome(
            plan.pairs,
            work_by_id[work_id],
            episode["stress_v3_trajectory"],
        )
        if persisted != recomputed:
            raise ValueError(
                "Candidate verified outcome conflicts with recomputed evidence."
            )
        disk_by_id[work_id] = {
            "work_id": work_id,
            "relative_path": f"episodes/{path.name}",
            "artifact_sha256": str(artifact["content_sha256"]),
        }
    for work_id, reference in checkpoint_by_id.items():
        if disk_by_id.get(work_id) != reference:
            raise ValueError("Candidate checkpoint and episode integrity drifted.")
    if checkpoint_by_id != disk_by_id:
        ordered = [
            disk_by_id[item.work_id]
            for item in plan.schedule
            if item.work_id in disk_by_id
        ]
        write_json_atomic(str(target / "CHECKPOINT.json"), checkpoint_document(ordered))
    return disk_by_id


def validate_episode(
    expected_work_id: str,
    episode: Mapping[str, object],
    *,
    expected_lineage: Mapping[str, object] | None = None,
) -> dict[str, object]:
    if not isinstance(episode, Mapping):
        raise ValueError("Candidate episode must be a JSON mapping.")
    normalized = dict(episode)
    trajectory = normalized.get("stress_v3_trajectory")
    if (
        not isinstance(trajectory, Mapping)
        or trajectory.get("work_id") != expected_work_id
    ):
        raise ValueError("Candidate episode evidence ownership drifted.")
    trace = trajectory.get("trace")
    if not isinstance(trace, Mapping) or normalized.get("error") != trace.get("error"):
        raise ValueError("Candidate episode and trace error fields drifted.")
    if expected_lineage is not None and any(
        normalized.get(key) != value for key, value in expected_lineage.items()
    ):
        raise ValueError("Candidate episode runtime lineage drifted.")
    document_sha256(normalized)
    return normalized


def episode_lineage(plan: CandidateCampaignPlan, work: object) -> dict[str, object]:
    bundle_by_case = {
        item.simulator_case.case_id: item for item in plan.runtime_bundles
    }
    bundle = bundle_by_case.get(work.case_id)
    if bundle is None:
        raise ValueError("Candidate work has no frozen runtime lineage.")
    return {
        "stress_v3_runtime_adapter_version": bundle.lineage.adapter_version,
        "stress_v3_runtime_case_sha256": bundle.lineage.runtime_case_sha256,
        "stress_v3_source_pair_fingerprint": (bundle.lineage.source_pair_fingerprint),
        "stress_v3_simulator_seed": bundle.lineage.simulator_seed,
    }


def read_episode_artifact(
    path: Path, *, expected_work_id: str | None = None
) -> dict[str, object]:
    artifact = read_hashed_document(path, artifact_name="Candidate episode artifact")
    expected_fields = {
        "artifact_type",
        "schema_version",
        "work_id",
        "invocation_id",
        "invocation_intent_sha256",
        "attempt_sha256",
        "episode",
        "episode_sha256",
        "verified_outcome",
        "verified_outcome_sha256",
        "content_sha256",
    }
    if (
        set(artifact) != expected_fields
        or artifact["artifact_type"] != ("stress_v3_candidate_episode_v2")
        or artifact["schema_version"] != 2
    ):
        raise ValueError("Candidate episode artifact fields drifted.")
    work_id = artifact["work_id"]
    if not isinstance(work_id, str) or (
        expected_work_id is not None and work_id != expected_work_id
    ):
        raise ValueError("Candidate episode artifact ownership drifted.")
    episode = validate_episode(work_id, artifact["episode"])
    if artifact["episode_sha256"] != document_sha256(episode):
        raise ValueError("Candidate episode payload hash did not verify.")
    outcome = artifact["verified_outcome"]
    if not isinstance(outcome, Mapping) or artifact[
        "verified_outcome_sha256"
    ] != document_sha256(dict(outcome)):
        raise ValueError("Candidate verified outcome hash did not verify.")
    verified = CandidateValidationOutcome(**dict(outcome))
    if verified.work_id != work_id:
        raise ValueError("Candidate verified outcome ownership drifted.")
    return artifact


def read_verified_episode_artifact(
    *,
    target: Path,
    manifest: Mapping[str, object],
    plan: CandidateCampaignPlan,
    work: object,
    reference: Mapping[str, str],
) -> tuple[dict[str, object], CandidateValidationOutcome]:
    path = target / reference["relative_path"]
    artifact = read_episode_artifact(path, expected_work_id=work.work_id)
    if artifact["content_sha256"] != reference["artifact_sha256"]:
        raise ValueError("Candidate episode ledger integrity drifted.")
    _verify_episode_invocation_reference(
        target=target,
        manifest=manifest,
        artifact=artifact,
        work_id=work.work_id,
    )
    episode = validate_episode(
        work.work_id,
        artifact["episode"],
        expected_lineage=episode_lineage(plan, work),
    )
    persisted = CandidateValidationOutcome(**artifact["verified_outcome"])
    recomputed = recompute_candidate_outcome(
        plan.pairs,
        work,
        episode["stress_v3_trajectory"],
    )
    if persisted != recomputed:
        raise ValueError(
            "Candidate verified outcome conflicts with recomputed evidence."
        )
    return artifact, persisted


def _verify_episode_invocation_reference(
    *,
    target: Path,
    manifest: Mapping[str, object],
    artifact: Mapping[str, object],
    work_id: str,
) -> None:
    invocation_id = artifact["invocation_id"]
    if not isinstance(invocation_id, str):
        raise ValueError("Candidate episode invocation ID drifted.")
    intent = read_hashed_document(
        target / "invocations" / f"{invocation_id}.intent.json",
        artifact_name="Candidate invocation intent",
    )
    planned = intent.get("planned_work_ids")
    if (
        intent.get("content_sha256") != artifact["invocation_intent_sha256"]
        or not isinstance(planned, list)
        or work_id not in planned
    ):
        raise ValueError("Candidate episode invocation intent binding drifted.")
    for field in (
        "authorization_sha256",
        "source_state_sha256",
        "runtime_binding_sha256",
        "schedule_sha256",
    ):
        if intent.get(field) != manifest[field]:
            raise ValueError("Candidate episode invocation provenance drifted.")
    attempt = read_candidate_attempt(
        target=target,
        manifest=manifest,
        invocation_id=invocation_id,
        invocation_intent_sha256=str(artifact["invocation_intent_sha256"]),
        work_id=work_id,
    )
    if artifact["attempt_sha256"] != attempt["content_sha256"]:
        raise ValueError("Candidate episode attempt binding drifted.")


def _index_references(
    values: list[object], *, expected_ids: set[str]
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    expected_fields = {"work_id", "relative_path", "artifact_sha256"}
    for value in values:
        if not isinstance(value, Mapping) or set(value) != expected_fields:
            raise ValueError("Candidate checkpoint reference fields drifted.")
        reference = {key: str(value[key]) for key in expected_fields}
        work_id = reference["work_id"]
        if work_id not in expected_ids or work_id in result:
            raise ValueError("Candidate checkpoint work IDs drifted.")
        if reference["relative_path"] != f"episodes/{episode_filename(work_id)}":
            raise ValueError("Candidate checkpoint episode path drifted.")
        result[work_id] = reference
    return result


__all__ = [
    "checkpoint_document",
    "episode_lineage",
    "episode_filename",
    "load_and_reconcile",
    "manifest_document",
    "read_episode_artifact",
    "read_verified_episode_artifact",
    "read_hashed_document",
    "validate_episode",
    "validate_manifest_plan_binding",
]

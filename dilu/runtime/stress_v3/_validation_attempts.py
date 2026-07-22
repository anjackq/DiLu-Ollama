"""Append-only per-work attempt claims for candidate validation."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from ..protocol_locks import document_sha256
from ._validation_io import (
    episode_filename,
    read_hashed_document,
    write_json_create_new,
)


def claim_candidate_episode(
    *,
    target: Path,
    manifest: Mapping[str, object],
    invocation_id: str,
    invocation_intent_sha256: str,
    work_id: str,
) -> dict[str, object]:
    intent = read_hashed_document(
        target / "invocations" / f"{invocation_id}.intent.json",
        artifact_name="Candidate invocation intent",
    )
    planned = intent.get("planned_work_ids")
    if (
        intent.get("content_sha256") != invocation_intent_sha256
        or not isinstance(planned, list)
        or work_id not in planned
    ):
        raise ValueError("Candidate attempt drifted from its invocation intent.")
    _verify_provenance(intent, manifest)
    body: dict[str, object] = {
        "artifact_type": "stress_v3_candidate_episode_attempt_v1",
        "schema_version": 1,
        "invocation_id": invocation_id,
        "invocation_intent_sha256": invocation_intent_sha256,
        "work_id": work_id,
        "authorization_sha256": manifest["authorization_sha256"],
        "source_state_sha256": manifest["source_state_sha256"],
        "runtime_binding_sha256": manifest["runtime_binding_sha256"],
        "schedule_sha256": manifest["schedule_sha256"],
    }
    document = {**body, "content_sha256": document_sha256(body)}
    try:
        write_json_create_new(attempt_path(target, work_id), document)
    except FileExistsError as error:
        raise FileExistsError(
            "Candidate episode attempt is already claimed; automatic replay is forbidden."
        ) from error
    return document


def read_candidate_attempt(
    *,
    target: Path,
    manifest: Mapping[str, object],
    invocation_id: str,
    invocation_intent_sha256: str,
    work_id: str,
) -> dict[str, object]:
    document = read_hashed_document(
        attempt_path(target, work_id),
        artifact_name="Candidate episode attempt",
    )
    expected_fields = {
        "artifact_type",
        "schema_version",
        "invocation_id",
        "invocation_intent_sha256",
        "work_id",
        "authorization_sha256",
        "source_state_sha256",
        "runtime_binding_sha256",
        "schedule_sha256",
        "content_sha256",
    }
    if (
        set(document) != expected_fields
        or document["artifact_type"] != "stress_v3_candidate_episode_attempt_v1"
        or document["schema_version"] != 1
        or document["invocation_id"] != invocation_id
        or document["invocation_intent_sha256"] != invocation_intent_sha256
        or document["work_id"] != work_id
    ):
        raise ValueError("Candidate episode attempt fields drifted.")
    _verify_provenance(document, manifest)
    return document


def attempt_path(target: Path, work_id: str) -> Path:
    return target / "attempts" / episode_filename(work_id)


def _verify_provenance(
    document: Mapping[str, object], manifest: Mapping[str, object]
) -> None:
    for field in (
        "authorization_sha256",
        "source_state_sha256",
        "runtime_binding_sha256",
        "schedule_sha256",
    ):
        if document.get(field) != manifest[field]:
            raise ValueError("Candidate episode attempt provenance drifted.")


__all__ = ["claim_candidate_episode", "read_candidate_attempt"]

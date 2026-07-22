"""Independent authorization contracts for live Stress V3 validation."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Mapping

from ..path_utils import write_json_atomic
from ..protocol_locks import document_sha256
from .runtime_cases import RUNTIME_ADAPTER_VERSION
from .validation_campaign import CandidateCampaignPlan


_FIELDS = {
    "artifact_type",
    "schema_version",
    "phase",
    "status",
    "authorization_id",
    "science_lock_sha256",
    "candidate_bundle_sha256",
    "schedule_sha256",
    "source_state_sha256",
    "runtime_binding_sha256",
    "runtime_adapter_version",
    "simulator_episode_budget",
    "content_sha256",
}


def build_candidate_authorization(
    *,
    plan: CandidateCampaignPlan,
    source_state_sha256: str,
    runtime_binding_sha256: str,
    authorization_id: str,
) -> dict[str, object]:
    if not isinstance(plan, CandidateCampaignPlan):
        raise ValueError("Candidate authorization requires a typed plan.")
    _require_sha256("source_state_sha256", source_state_sha256)
    _require_sha256("runtime_binding_sha256", runtime_binding_sha256)
    _require_text("authorization_id", authorization_id)
    body: dict[str, object] = {
        "artifact_type": "stress_v3_non_llm_validation_authorization_v1",
        "schema_version": 1,
        "phase": "candidate",
        "status": "authorized",
        "authorization_id": authorization_id,
        "science_lock_sha256": plan.science_lock_sha256,
        "candidate_bundle_sha256": plan.candidate_bundle_sha256,
        "schedule_sha256": plan.schedule_sha256,
        "source_state_sha256": source_state_sha256,
        "runtime_binding_sha256": runtime_binding_sha256,
        "runtime_adapter_version": RUNTIME_ADAPTER_VERSION,
        "simulator_episode_budget": 720,
    }
    body["content_sha256"] = document_sha256(body)
    return body


def verify_candidate_authorization(
    value: Mapping[str, object],
    *,
    plan: CandidateCampaignPlan,
    source_state_sha256: str,
    runtime_binding_sha256: str,
) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != _FIELDS:
        raise ValueError("Candidate authorization fields drifted.")
    document = dict(value)
    supplied_hash = document.pop("content_sha256")
    if supplied_hash != document_sha256(document):
        raise ValueError("Candidate authorization content hash did not verify.")
    expected = build_candidate_authorization(
        plan=plan,
        source_state_sha256=source_state_sha256,
        runtime_binding_sha256=runtime_binding_sha256,
        authorization_id=str(document["authorization_id"]),
    )
    if dict(value) != expected:
        raise ValueError("Candidate authorization binding or budget drifted.")
    return dict(value)


def prepare_candidate_authorization_artifact(
    *,
    output: Path,
    plan: CandidateCampaignPlan,
    source_state_sha256: str,
    runtime_binding_sha256: str,
    authorization_id: str,
    private_root_checker: Callable[[Path], None],
) -> dict[str, object]:
    target = Path(output).resolve(strict=False)
    private_root_checker(target.parent)
    if target.exists():
        raise FileExistsError(
            "Candidate authorization refuses to overwrite an artifact."
        )
    document = build_candidate_authorization(
        plan=plan,
        source_state_sha256=source_state_sha256,
        runtime_binding_sha256=runtime_binding_sha256,
        authorization_id=authorization_id,
    )
    write_json_atomic(str(target), document)
    return document


def _require_sha256(name: str, value: object) -> None:
    if (
        not isinstance(value, str)
        or not value.startswith("sha256:")
        or len(value) != 71
    ):
        raise ValueError(f"{name} must be a full sha256 digest.")


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be canonical text.")


__all__ = [
    "build_candidate_authorization",
    "prepare_candidate_authorization_artifact",
    "verify_candidate_authorization",
]

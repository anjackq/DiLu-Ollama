"""Independent closeout for a complete Stress V3 candidate campaign."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from ..path_utils import read_json_object_strict, write_json_atomic
from ..protocol_locks import document_sha256
from ._sealing_recompute import recompute_candidate_outcomes
from ._validation_models import CandidateSelectionResult
from ._validation_selection import select_validated_candidates
from .validation_campaign import CandidateCampaignPlan
from .validation_store import CandidateCampaignStore


def finalize_candidate_campaign(
    *,
    plan: CandidateCampaignPlan,
    store: CandidateCampaignStore,
) -> CandidateSelectionResult:
    if not isinstance(plan, CandidateCampaignPlan):
        raise ValueError("Candidate finalization requires a typed campaign plan.")
    if store.pending_items():
        raise ValueError(
            "Candidate campaign is incomplete; all 720 episodes are required."
        )
    trajectories, persisted_outcomes = store.verified_evidence()
    provenance = store.complete_invocation_provenance()
    if len(trajectories) != 720:
        raise ValueError("Candidate campaign requires exactly 720 trajectories.")
    outcomes = recompute_candidate_outcomes(
        plan.pairs,
        plan.schedule,
        trajectories,
    )
    if persisted_outcomes != outcomes:
        raise ValueError(
            "Persisted verified outcomes conflict with independent recomputation."
        )
    selection = select_validated_candidates(plan.pairs, plan.schedule, outcomes)
    paths = _finalization_paths(store.root)
    trajectory_document = _hashed_document(
        {
            "artifact_type": "stress_v3_candidate_trajectories_v2",
            "schema_version": 2,
            "schedule_sha256": plan.schedule_sha256,
            "campaign_provenance": provenance,
            "trajectory_count": len(trajectories),
            "trajectories": list(trajectories),
        }
    )
    outcome_document = _hashed_document(
        {
            "artifact_type": "stress_v3_candidate_outcomes_v2",
            "schema_version": 2,
            "schedule_sha256": plan.schedule_sha256,
            "campaign_provenance": provenance,
            "outcome_count": len(outcomes),
            "outcomes": [item.to_dict() for item in outcomes],
        }
    )
    selection_document = _hashed_document(
        {
            **selection.to_dict(),
            "artifact_type": "stress_v3_candidate_selection_v2",
            "schema_version": 2,
            "schedule_sha256": plan.schedule_sha256,
            "campaign_provenance": provenance,
        }
    )
    documents = {
        "trajectories": trajectory_document,
        "outcomes": outcome_document,
        "selection": selection_document,
    }
    for name, path in paths.items():
        _write_missing_or_verify(path, documents[name], artifact_name=name)
    return selection


def _finalization_paths(root: Path) -> dict[str, Path]:
    return {
        "trajectories": root / "candidate_trajectories.json",
        "outcomes": root / "candidate_outcomes.json",
        "selection": root / "candidate_selection.json",
    }


def _hashed_document(body: Mapping[str, object]) -> dict[str, object]:
    normalized = dict(body)
    return {**normalized, "content_sha256": document_sha256(normalized)}


def _write_missing_or_verify(
    path: Path,
    expected: Mapping[str, object],
    *,
    artifact_name: str,
) -> None:
    if path.exists():
        observed = read_json_object_strict(
            path,
            artifact_name=f"candidate finalization {artifact_name}",
        )
        if observed != expected:
            raise ValueError(
                f"Existing candidate finalization {artifact_name} conflicts "
                "with independent recomputation."
            )
        return
    write_json_atomic(str(path), dict(expected))


__all__ = ["finalize_candidate_campaign"]

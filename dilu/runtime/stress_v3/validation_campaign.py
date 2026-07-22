"""Fail-closed orchestration for Stress V3 non-LLM validation campaigns."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Mapping

from ..protocol_locks import document_sha256, verify_lock_document
from ._validation_models import CandidateValidationWorkItem
from ._validation_selection import build_candidate_validation_schedule
from .generator import candidate_bundle_bytes
from .runtime_cases import (
    RUNTIME_ADAPTER_VERSION,
    StressV3RuntimeBundle,
    compile_runtime_cases,
)
from .runtime_evidence import StressV3RuntimeEvidenceAdapter
from .schema import CounterfactualPair


@dataclass(frozen=True)
class CandidateCampaignPlan:
    pairs: tuple[CounterfactualPair, ...]
    runtime_bundles: tuple[StressV3RuntimeBundle, ...]
    schedule: tuple[CandidateValidationWorkItem, ...]
    science_lock_sha256: str
    candidate_bundle_sha256: str
    schedule_sha256: str


def build_candidate_campaign_plan(
    *,
    pairs: tuple[CounterfactualPair, ...],
    science_lock: Mapping[str, object],
) -> CandidateCampaignPlan:
    verified_science = verify_lock_document(science_lock)
    if verified_science.get("artifact_type") != "scientific_protocol_lock_v1":
        raise ValueError("Candidate validation requires a scientific protocol lock.")
    runtime_bundles = compile_runtime_cases(pairs)
    schedule = build_candidate_validation_schedule(pairs)
    by_case = {
        item.simulator_case.case_id: item.lineage.runtime_case_sha256
        for item in runtime_bundles
    }
    schedule_document = [
        {
            **item.to_dict(),
            "runtime_case_sha256": by_case[item.case_id],
            "runtime_adapter_version": RUNTIME_ADAPTER_VERSION,
        }
        for item in schedule
    ]
    candidate_document = json.loads(candidate_bundle_bytes(pairs))
    return CandidateCampaignPlan(
        pairs=pairs,
        runtime_bundles=runtime_bundles,
        schedule=schedule,
        science_lock_sha256=document_sha256(verified_science),
        candidate_bundle_sha256=document_sha256(candidate_document),
        schedule_sha256=document_sha256(schedule_document),
    )


def candidate_plan_document(plan: CandidateCampaignPlan) -> dict[str, object]:
    if not isinstance(plan, CandidateCampaignPlan):
        raise ValueError("Candidate plan document requires a typed campaign plan.")
    return {
        "artifact_type": "stress_v3_candidate_campaign_plan_v1",
        "schema_version": 1,
        "candidate_pairs": len(plan.pairs),
        "candidate_cases": len(plan.runtime_bundles),
        "candidate_episodes": len(plan.schedule),
        "downstream_shortcut_episodes": 1560,
        "policy_roles": sorted({item.policy_role for item in plan.schedule}),
        "execution_modes": sorted({item.execution_mode for item in plan.schedule}),
        "runtime_adapter_version": RUNTIME_ADAPTER_VERSION,
        "science_lock_sha256": plan.science_lock_sha256,
        "candidate_bundle_sha256": plan.candidate_bundle_sha256,
        "schedule_sha256": plan.schedule_sha256,
    }


def candidate_runtime_binding_document(
    *,
    config: Mapping[str, object],
    env_type: str,
    env_config_map: Mapping[str, object],
) -> dict[str, object]:
    if not isinstance(config, Mapping) or not isinstance(env_config_map, Mapping):
        raise ValueError("Candidate runtime binding requires mapping inputs.")
    if not isinstance(env_type, str) or not env_type.strip():
        raise ValueError("Candidate runtime binding requires a canonical env ID.")
    if env_type not in env_config_map:
        raise ValueError("Candidate runtime binding environment is unresolved.")
    body: dict[str, object] = {
        "artifact_type": "stress_v3_candidate_runtime_binding_v1",
        "schema_version": 1,
        "runtime_config_sha256": document_sha256(dict(config)),
        "env_type": env_type,
        "env_config_map_sha256": document_sha256(dict(env_config_map)),
        "execution_mode": "unshielded_operational",
        "safety_shields_enabled": False,
        "runtime_adapter_version": RUNTIME_ADAPTER_VERSION,
    }
    return {**body, "content_sha256": document_sha256(body)}


def execute_candidate_work_item(
    *,
    plan: CandidateCampaignPlan,
    work: CandidateValidationWorkItem,
    config: dict[str, Any],
    env_config_map: dict[str, dict[str, Any]],
    env_type: str,
    episode_runner: Callable[..., dict[str, object]],
) -> dict[str, object]:
    if not isinstance(plan, CandidateCampaignPlan):
        raise ValueError("Candidate execution requires a typed campaign plan.")
    if work not in plan.schedule:
        raise ValueError("Candidate work item drifted from the frozen schedule.")
    bundle_by_case = {
        item.simulator_case.case_id: item for item in plan.runtime_bundles
    }
    bundle = bundle_by_case[work.case_id]
    from .validation_policies import resolve_candidate_policy

    policy = resolve_candidate_policy(work, bundle)
    evidence_adapter = StressV3RuntimeEvidenceAdapter(
        case_id=work.case_id,
        policy_id=work.policy_id,
        execution_mode=work.execution_mode,
    )
    episode = episode_runner(
        config=config,
        env_config_map=env_config_map,
        env_type=env_type,
        case=bundle.simulator_case.to_dict(),
        policy=policy,
        safety_shields_enabled=False,
        stress_v3_runtime_bundle=bundle,
        stress_v3_evidence_adapter=evidence_adapter,
        stress_v3_work_id=work.work_id,
    )
    if not isinstance(episode, dict):
        raise ValueError("Candidate episode runner returned an invalid record.")
    trajectory = episode.get("stress_v3_trajectory")
    if not isinstance(trajectory, Mapping) or trajectory.get("work_id") != work.work_id:
        raise ValueError("Candidate episode evidence ownership drifted.")
    expected_lineage = {
        "stress_v3_runtime_adapter_version": bundle.lineage.adapter_version,
        "stress_v3_runtime_case_sha256": bundle.lineage.runtime_case_sha256,
        "stress_v3_source_pair_fingerprint": bundle.lineage.source_pair_fingerprint,
        "stress_v3_simulator_seed": bundle.lineage.simulator_seed,
    }
    if any(episode.get(key) != value for key, value in expected_lineage.items()):
        raise ValueError("Candidate episode runtime lineage drifted.")
    return episode


__all__ = [
    "CandidateCampaignPlan",
    "build_candidate_campaign_plan",
    "candidate_runtime_binding_document",
    "candidate_plan_document",
    "execute_candidate_work_item",
]

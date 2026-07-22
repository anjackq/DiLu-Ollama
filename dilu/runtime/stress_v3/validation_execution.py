"""Resumable execution loop for authorized Stress V3 candidate validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

from ._sealing_recompute import recompute_candidate_outcome
from ._validation_invocations import CandidateInvocationResult
from .validation_campaign import (
    CandidateCampaignPlan,
    candidate_runtime_binding_document,
    execute_candidate_work_item,
)
from .validation_store import CandidateCampaignStore


def open_and_run_candidate_campaign(
    *,
    plan: CandidateCampaignPlan,
    authorization: Mapping[str, object],
    source_state_sha256: str,
    runtime_binding: Mapping[str, object],
    root: Path,
    resume: bool,
    private_root_checker: Callable[[Path], None],
    config: dict[str, Any],
    env_config_map: dict[str, dict[str, Any]],
    env_type: str,
    episode_runner: Callable[..., dict[str, object]],
    max_episodes: int,
) -> tuple[CandidateInvocationResult, CandidateCampaignStore]:
    expected_binding = candidate_runtime_binding_document(
        config=config,
        env_type=env_type,
        env_config_map=env_config_map,
    )
    if dict(runtime_binding) != expected_binding:
        raise ValueError("Candidate runtime binding drifted before execution.")
    store = CandidateCampaignStore.open(
        root=root,
        plan=plan,
        authorization=authorization,
        source_state_sha256=source_state_sha256,
        runtime_binding_sha256=str(expected_binding["content_sha256"]),
        resume=resume,
        private_root_checker=private_root_checker,
    )
    completed = run_candidate_campaign(
        plan=plan,
        store=store,
        config=config,
        env_config_map=env_config_map,
        env_type=env_type,
        episode_runner=episode_runner,
        max_episodes=max_episodes,
    )
    return completed, store


def run_candidate_campaign(
    *,
    plan: CandidateCampaignPlan,
    store: CandidateCampaignStore,
    config: dict[str, Any],
    env_config_map: dict[str, dict[str, Any]],
    env_type: str,
    episode_runner: Callable[..., dict[str, object]],
    max_episodes: int,
) -> CandidateInvocationResult:
    """Execute only pending work and persist each episode before continuing."""

    if (
        isinstance(max_episodes, bool)
        or not isinstance(max_episodes, int)
        or max_episodes < 1
    ):
        raise ValueError("max_episodes must be a positive integer.")
    invocation = store.begin_invocation(max_episodes=max_episodes)
    work_by_id = {item.work_id: item for item in plan.schedule}
    pending_ids = {item.work_id for item in store.pending_items()}
    for work_id in invocation.planned_work_ids:
        if work_id not in pending_ids:
            continue
        work = work_by_id[work_id]
        claimed = False
        try:
            store.claim_episode(work=work, invocation=invocation)
            claimed = True
            episode = execute_candidate_work_item(
                plan=plan,
                work=work,
                config=config,
                env_config_map=env_config_map,
                env_type=env_type,
                episode_runner=episode_runner,
            )
            outcome = recompute_candidate_outcome(
                plan.pairs,
                work,
                episode["stress_v3_trajectory"],
            )
            if (
                not outcome.evidence_complete
                or not outcome.replay_valid
                or outcome.error is not None
            ):
                raise ValueError(
                    "Candidate episode did not produce admissible replay evidence."
                )
            store.record_episode(
                work=work,
                episode=episode,
                invocation=invocation,
                verified_outcome=outcome,
            )
        except Exception as error:
            if claimed:
                store.record_execution_fault(
                    work=work,
                    invocation=invocation,
                    error=error,
                )
            raise
    return store.finish_invocation(invocation)


__all__ = ["open_and_run_candidate_campaign", "run_candidate_campaign"]

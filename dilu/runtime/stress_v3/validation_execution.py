"""Resumable execution loop for authorized Stress V3 candidate validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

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
) -> tuple[int, CandidateCampaignStore]:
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
) -> int:
    """Execute only pending work and persist each episode before continuing."""

    completed = 0
    for work in store.pending_items():
        try:
            episode = execute_candidate_work_item(
                plan=plan,
                work=work,
                config=config,
                env_config_map=env_config_map,
                env_type=env_type,
                episode_runner=episode_runner,
            )
        except Exception as error:
            store.record_execution_fault(work=work, error=error)
            raise
        store.record_episode(work=work, episode=episode)
        completed += 1
    return completed


__all__ = ["open_and_run_candidate_campaign", "run_candidate_campaign"]

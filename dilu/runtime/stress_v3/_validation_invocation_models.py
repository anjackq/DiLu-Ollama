"""Frozen candidate invocation value objects."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateCampaignInvocation:
    invocation_id: str
    max_episodes: int
    completed_before: int
    planned_work_ids: tuple[str, ...]
    intent_sha256: str


@dataclass(frozen=True)
class CandidateInvocationResult:
    invocation_id: str
    completed_work_ids: tuple[str, ...]
    completed_total: int
    pending_total: int
    completion_sha256: str


__all__ = ["CandidateCampaignInvocation", "CandidateInvocationResult"]

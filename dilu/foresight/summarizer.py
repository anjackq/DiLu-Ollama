from __future__ import annotations

from .schemas import BranchCard, CandidateTrajectory, WorldModelResponse


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def branch_card_from_world_model_response(candidate: CandidateTrajectory, response: WorldModelResponse) -> BranchCard:
    min_clearance_m = float(response.free_space_summary.get("min_clearance_m", 0.0) or 0.0)
    overlap_ratio = float(response.collision_risk_summary.get("trajectory_overlap_ratio", 0.0) or 0.0)
    blocked_corridor = bool(response.free_space_summary.get("blocked_corridor", False))
    crossing_interference = bool(
        response.collision_risk_summary.get("likely_crossing_agent_interference", False)
    )
    clearance_risk = _clamp01((10.0 - min_clearance_m) / 10.0)
    overlap_risk = _clamp01(overlap_ratio)
    blockage_risk = 0.25 if blocked_corridor else 0.0
    crossing_risk = 0.2 if crossing_interference else 0.0
    risk_score = round(_clamp01((0.45 * clearance_risk) + (0.35 * overlap_risk) + blockage_risk + crossing_risk), 4)
    progress_score = round(_clamp01(response.progress_proxy), 4)
    comfort_score = round(_clamp01(response.comfort_proxy), 4)
    recoverability_score = round(_clamp01((min_clearance_m / 12.0) * (1.0 - overlap_ratio)), 4)
    compact_summary = (
        f"{candidate.semantic_action}: clearance={min_clearance_m:.1f}m, "
        f"overlap={overlap_ratio:.2f}, progress={progress_score:.2f}, comfort={comfort_score:.2f}"
    )
    return BranchCard(
        branch_role="",
        semantic_action=candidate.semantic_action,
        action_id=candidate.action_id,
        feasible=bool(candidate.feasible),
        risk_score=risk_score,
        progress_score=progress_score,
        comfort_score=comfort_score,
        recoverability_score=recoverability_score,
        compact_summary=compact_summary,
        evidence_refs={
            "free_space_summary": dict(response.free_space_summary),
            "collision_risk_summary": dict(response.collision_risk_summary),
            "backend_metadata": dict(response.backend_metadata),
        },
        source=str(response.backend_metadata.get("backend", "world_model")),
    )

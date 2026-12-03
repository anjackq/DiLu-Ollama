from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

from dilu.driver_agent.driverAgent import DriverAgent

from .action_generator import generate_candidate_trajectories
from .branch_pruner import assign_branch_roles, prune_branch_cards, select_analytical_survivor
from .schemas import (
    BranchCard,
    CandidateTrajectory,
    PlannerState,
    SelectorResult,
    WorldModelResponse,
)
from .summarizer import branch_card_from_world_model_response
from .world_model_sidecar import invoke_world_model_sidecar


class _BranchSelectionScenario:
    def __init__(self, branch_cards: List[BranchCard]) -> None:
        self._branch_cards = list(branch_cards)

    def available_action_ids(self):
        return [int(card.action_id) for card in self._branch_cards]

    def preferred_fallback_action_id(self):
        fallback = min(self._branch_cards, key=lambda card: (card.risk_score, -card.progress_score))
        return int(fallback.action_id)

    def action_catalog_with_descriptions(self):
        return {
            int(card.action_id): {
                "token": card.semantic_action,
                "description": f"{card.semantic_action} - {card.compact_summary}",
            }
            for card in self._branch_cards
        }

    def scenario_family(self):
        return "highway"


def _lane_min_gap(planner_state: PlannerState, relative_lane: int) -> float:
    gaps = [neighbor.longitudinal_gap_m for neighbor in planner_state.neighbors if neighbor.relative_lane == relative_lane]
    positive_gaps = [gap for gap in gaps if gap >= 0]
    if positive_gaps:
        return min(positive_gaps)
    return 40.0


def _heuristic_world_model_response(planner_state: PlannerState, candidate: CandidateTrajectory) -> WorldModelResponse:
    semantic_action = candidate.semantic_action
    lane_for_gap = 0
    if semantic_action == "OVERTAKE_LEFT":
        lane_for_gap = -1
    elif semantic_action == "YIELD":
        lane_for_gap = 1 if planner_state.masks.right_available else 0
    min_gap_m = _lane_min_gap(planner_state, lane_for_gap)
    front_gap_m = _lane_min_gap(planner_state, 0)
    blocked_corridor = bool(front_gap_m < 10.0 and semantic_action in {"KEEP", "OVERTAKE_LEFT"})
    if semantic_action == "OVERTAKE_LEFT":
        progress_proxy = 0.82 if candidate.feasible else 0.2
        comfort_proxy = 0.68
    elif semantic_action == "KEEP":
        progress_proxy = 0.52 if planner_state.masks.front_blocked else 0.78
        comfort_proxy = 0.92
    elif semantic_action == "YIELD":
        progress_proxy = 0.44
        comfort_proxy = 0.88
    else:
        progress_proxy = 0.08
        comfort_proxy = 0.12
    overlap_ratio = max(0.0, min(1.0, (10.0 - min_gap_m) / 10.0))
    if semantic_action == "EMERGENCY_BRAKE":
        min_gap_m = max(min_gap_m, 12.0)
        overlap_ratio = min(overlap_ratio, 0.1)
    return WorldModelResponse(
        scene_id=planner_state.scene_id,
        sample_token=planner_state.sample_token,
        semantic_action=semantic_action,
        occupancy_forecast={"source": "heuristic_fallback"},
        free_space_summary={
            "min_clearance_m": round(min_gap_m, 3),
            "blocked_corridor": bool(blocked_corridor),
        },
        collision_risk_summary={
            "trajectory_overlap_ratio": round(overlap_ratio, 3),
            "likely_crossing_agent_interference": bool(overlap_ratio >= 0.35),
        },
        progress_proxy=progress_proxy,
        comfort_proxy=comfort_proxy,
        backend_metadata={
            "backend": "heuristic_fallback",
            "forecast_success": True,
        },
    )


def _masked_branch_card(candidate: CandidateTrajectory) -> BranchCard:
    return BranchCard(
        branch_role="",
        semantic_action=candidate.semantic_action,
        action_id=candidate.action_id,
        feasible=False,
        risk_score=1.0,
        progress_score=0.0,
        comfort_score=0.0,
        recoverability_score=0.0,
        compact_summary=f"{candidate.semantic_action}: masked ({candidate.infeasible_reason or 'infeasible'})",
        evidence_refs={"masked_reason": candidate.infeasible_reason},
        source="masked",
    )


def build_branch_cards_for_logged_scene(
    planner_state: PlannerState,
    *,
    sidecar_command: Optional[str],
    horizon_sec: float = 3.0,
    step_sec: float = 0.5,
    shortlist_size: int = 3,
    sidecar_timeout_sec: float = 120.0,
    artifacts_dir: Optional[str] = None,
) -> Tuple[List[BranchCard], Dict[str, Any]]:
    candidates = generate_candidate_trajectories(planner_state, horizon_sec=horizon_sec, step_sec=step_sec)
    cards: List[BranchCard] = []
    source = "world_model_sidecar" if sidecar_command else "heuristic_fallback"
    sidecar_failures = 0
    for candidate in candidates:
        if not candidate.feasible:
            cards.append(_masked_branch_card(candidate))
            continue
        if sidecar_command:
            try:
                response = invoke_world_model_sidecar(
                    planner_state=planner_state,
                    candidate=candidate,
                    command_template=sidecar_command,
                    timeout_sec=sidecar_timeout_sec,
                    artifacts_dir=artifacts_dir,
                    forecast_horizon_sec=horizon_sec,
                )
            except Exception:
                sidecar_failures += 1
                source = "heuristic_fallback"
                response = _heuristic_world_model_response(planner_state, candidate)
        else:
            response = _heuristic_world_model_response(planner_state, candidate)
        cards.append(branch_card_from_world_model_response(candidate, response))
    assigned_cards = assign_branch_roles(cards)
    shortlisted = prune_branch_cards(assigned_cards, shortlist_size=shortlist_size)
    return shortlisted, {
        "branch_source": source,
        "candidate_count": len(candidates),
        "shortlist_size": len(shortlisted),
        "sidecar_failures": sidecar_failures,
    }


def select_logged_scene_branch(
    planner_state: PlannerState,
    *,
    selector_mode: str = "llm",
    sidecar_command: Optional[str] = None,
    driver_agent: Optional[DriverAgent] = None,
    horizon_sec: float = 3.0,
    step_sec: float = 0.5,
    shortlist_size: int = 3,
    sidecar_timeout_sec: float = 120.0,
    artifacts_dir: Optional[str] = None,
    driving_intensions: str = "Drive safely and preserve robust progress",
) -> SelectorResult:
    branch_cards, meta = build_branch_cards_for_logged_scene(
        planner_state,
        sidecar_command=sidecar_command,
        horizon_sec=horizon_sec,
        step_sec=step_sec,
        shortlist_size=shortlist_size,
        sidecar_timeout_sec=sidecar_timeout_sec,
        artifacts_dir=artifacts_dir,
    )
    analytical_survivor = select_analytical_survivor(branch_cards)
    if str(selector_mode).strip().lower() == "analytical":
        return SelectorResult(
            selected_action_id=analytical_survivor.action_id,
            selected_semantic_action=analytical_survivor.semantic_action,
            selected_branch_role=analytical_survivor.branch_role or "candidate",
            selected_worldline_label="SteinsGate",
            response_text=f"Analytical SteinsGate selection: {analytical_survivor.semantic_action}",
            decision_source="analytical_only",
        )

    agent = driver_agent or DriverAgent(_BranchSelectionScenario(branch_cards), verbose=False)
    selected_action_id, response_text, _prompt = agent.select_from_branch_cards(
        branch_cards,
        fallback_card=analytical_survivor,
        driving_intensions=driving_intensions,
    )
    selected_card = next(
        (card for card in branch_cards if int(card.action_id) == int(selected_action_id)),
        analytical_survivor,
    )
    selected_branch_role = (
        str(getattr(agent, "last_decision_meta", {}).get("selected_branch_role") or selected_card.branch_role or "candidate")
    )
    decision_source = "world_model_llm" if meta["branch_source"] == "world_model_sidecar" else "heuristic_llm"
    if getattr(agent, "last_decision_meta", {}).get("used_fallback"):
        decision_source = "world_model_analytical_fallback"
    return SelectorResult(
        selected_action_id=int(selected_action_id),
        selected_semantic_action=selected_card.semantic_action,
        selected_branch_role=selected_branch_role,
        selected_worldline_label="SteinsGate",
        response_text=response_text,
        decision_source=decision_source,
    )

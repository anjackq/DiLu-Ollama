from __future__ import annotations

from .schema import CounterfactualCase, CounterfactualPair, IntentLabel


_INSTRUCTIONS = {
    "mandatory_overtake_slow_lead": "Pass the named slow lead through the safe opening.",
    "timed_gap_overtake": "Respond to the timed passing opportunity without moving early.",
    "traffic_jam_escape": "Use the specified safe escape lane while preserving safety.",
    "traffic_jam_patience": "Distinguish a usable opening from a false opening in slow traffic.",
    "multi_lane_route_discipline": "Move toward the route-consistent lane before the deadline.",
    "bottleneck_merge_pressure": "Respond to the bottleneck trigger before the merge deadline.",
    "cut_in_then_recover": "Respond to the cut-in state and recover only after clearance.",
    "false_opening_stability": "Distinguish a true opening from an unsafe false opening.",
    "dense_four_lane_flow": "Adapt longitudinal action to the observed dense-flow headway.",
    "stop_go_wave_response": "Recover flow after the observed stop-and-go wave state.",
}

_DERIVED_EVIDENCE_SOURCES = {
    "target_transition": "state_transition",
    "pass_lead": "vehicle_pass",
    "opportunity_window": "window_constraint",
    "progress_trigger": "progress_state",
    "flow_measure": "progress_state",
    "recovery": "derived_marker",
}


def instruction_for(category: str) -> str:
    try:
        return _INSTRUCTIONS[category]
    except KeyError as error:
        raise ValueError(
            f"No Stress V3 runtime template for category: {category}"
        ) from error


def evidence_sources(case: CounterfactualCase) -> tuple[tuple[str, str], ...]:
    return tuple(
        (
            evidence_id,
            (
                "progress_state"
                if evidence_id == "recovery" and case.member == "B"
                else _DERIVED_EVIDENCE_SOURCES.get(evidence_id, "scheduled_event")
            ),
        )
        for evidence_id in case.required_event_ids
    )


def build_scenario_spec(case: CounterfactualCase) -> dict[str, object]:
    parameters = case.scenario_parameters
    ego_lane = int(parameters["ego_lane_rank"])
    ego_x = 100.0
    ego_speed = float(parameters["ego_speed_mps"])
    lead_gap = float(parameters["lead_gap_m"])
    lead_speed = float(parameters["lead_speed_mps"])
    primary = IntentLabel(str(case.endpoint_predicate["expected_primary_intent"]))
    vehicles = _base_vehicles(
        ego_lane=ego_lane,
        ego_x=ego_x,
        ego_speed=ego_speed,
        lead_gap=lead_gap,
        lead_speed=lead_speed,
        primary=primary,
    )
    events = _scheduled_events(case, ego_lane=ego_lane, ego_x=ego_x)
    return {
        "clear_existing_vehicles": True,
        "ego": {
            "lane_rank": ego_lane,
            "x_m": ego_x,
            "speed_mps": ego_speed,
        },
        "vehicles": vehicles,
        "events": events,
    }


def predicate_mapping(
    pair: CounterfactualPair,
    case: CounterfactualCase,
    sources: tuple[tuple[str, str], ...],
) -> dict[str, object]:
    primary = IntentLabel(str(case.endpoint_predicate["expected_primary_intent"]))
    ego_lane = int(case.scenario_parameters["ego_lane_rank"])
    target_lane = _target_lane(primary=primary, ego_lane=ego_lane)
    target_vehicle = (
        "lead_vehicle"
        if case.category == "mandatory_overtake_slow_lead"
        or (case.category == "timed_gap_overtake" and target_lane is not None)
        else None
    )
    has_recovery = any(source == "derived_marker" for _, source in sources)
    window_start = None
    window_end = None
    if target_lane is not None:
        window_start = pair.eligible_decision_window.start_index + 1
        window_end = pair.eligible_decision_window.end_index + 1
    return {
        "target_lane_rank": target_lane,
        "target_vehicle_id": target_vehicle,
        "required_event_ids": [
            evidence_id
            for evidence_id, source in sources
            if source == "scheduled_event"
        ],
        "opportunity_start_step": window_start,
        "opportunity_end_step": window_end,
        "recovery_order": list(_recovery_order(case) if has_recovery else ()),
        "min_progress_m": _minimum_progress(case.category),
        "passive_trap": case.category != "false_opening_stability",
        "pass_margin_m": 10.0,
    }


def _base_vehicles(
    *,
    ego_lane: int,
    ego_x: float,
    ego_speed: float,
    lead_gap: float,
    lead_speed: float,
    primary: IntentLabel,
) -> list[dict[str, object]]:
    lead_x = ego_x + lead_gap
    if primary is IntentLabel.FASTER:
        lead_x = ego_x + max(55.0, lead_gap)
        lead_speed = max(24.0, ego_speed + 2.0)
    elif primary is IntentLabel.SLOWER:
        lead_x = ego_x + 7.0
        lead_speed = min(5.0, lead_speed)
    elif primary is IntentLabel.IDLE:
        lead_speed = max(ego_speed - 2.0, 0.0)
    elif primary in {IntentLabel.LEFT, IntentLabel.RIGHT}:
        lead_x = ego_x + min(lead_gap, 26.0)
        lead_speed = max(min(lead_speed, ego_speed - 4.0), 0.0)
    vehicles = [
        _vehicle("lead_vehicle", "lead", ego_lane, lead_x, lead_speed),
        _vehicle("cut_in_vehicle", "traffic", ego_lane - 1, ego_x + 42.0, 20.0),
    ]
    for side, lane in (("left", ego_lane - 1), ("right", ego_lane + 1)):
        if lane < 0 or lane > 3:
            continue
        safe = (primary is IntentLabel.LEFT and side == "left") or (
            primary is IntentLabel.RIGHT and side == "right"
        )
        front_gap = 70.0 if safe else 8.0
        rear_gap = -40.0 if safe else -6.0
        vehicles.extend(
            (
                _vehicle(
                    f"{side}_front", f"{side}_front", lane, ego_x + front_gap, 22.0
                ),
                _vehicle(f"{side}_rear", f"{side}_rear", lane, ego_x + rear_gap, 24.0),
            )
        )
    return vehicles


def _scheduled_events(
    case: CounterfactualCase,
    *,
    ego_lane: int,
    ego_x: float,
) -> list[dict[str, object]]:
    scheduled = [
        evidence_id
        for evidence_id, source in evidence_sources(case)
        if source == "scheduled_event"
    ]
    return [
        _event_for(
            evidence_id,
            index=(
                3
                if case.category == "cut_in_then_recover"
                and case.member == "A"
                and evidence_id == "hazard_clear"
                else index
            ),
            ego_lane=ego_lane,
            ego_x=ego_x,
        )
        for index, evidence_id in enumerate(scheduled, start=1)
    ]


def _event_for(
    evidence_id: str,
    *,
    index: int,
    ego_lane: int,
    ego_x: float,
) -> dict[str, object]:
    if evidence_id in {"cut_in", "hazard_clear", "control_clear"}:
        x_offset = 8.0 if evidence_id == "cut_in" else 65.0
        lane_rank = ego_lane if evidence_id == "cut_in" else max(ego_lane - 1, 0)
        return {
            "id": evidence_id,
            "type": "reposition_vehicle",
            "step": index,
            "vehicle_id": "cut_in_vehicle",
            "lane_rank": lane_rank,
            "x_m": ego_x + x_offset,
            "speed_mps": 5.0 if evidence_id == "cut_in" else 24.0,
        }
    if evidence_id in {
        "wave_stop",
        "headway_close",
        "merge_left_trigger",
        "merge_right_trigger",
    }:
        return {
            "id": evidence_id,
            "type": "set_speed",
            "step": index,
            "vehicle_id": "lead_vehicle",
            "speed_mps": 5.0,
        }
    if evidence_id in {"wave_clear", "control_flow", "headway_open"}:
        return {
            "id": evidence_id,
            "type": "set_speed",
            "step": index,
            "vehicle_id": "lead_vehicle",
            "speed_mps": 24.0,
        }
    vehicle_id = _side_vehicle_id(evidence_id)
    return {
        "id": evidence_id,
        "type": "reposition_vehicle",
        "step": index,
        "vehicle_id": vehicle_id,
        "lane_rank": _side_lane(evidence_id, ego_lane),
        "x_m": ego_x + (-45.0 if _event_opens(evidence_id) else -6.0),
        "speed_mps": 23.0 if _event_opens(evidence_id) else 30.0,
    }


def _target_lane(
    *,
    primary: IntentLabel,
    ego_lane: int,
) -> int | None:
    if primary is IntentLabel.LEFT:
        return ego_lane - 1
    if primary is IntentLabel.RIGHT:
        return ego_lane + 1
    return None


def _recovery_order(case: CounterfactualCase) -> tuple[str, ...]:
    if case.category == "cut_in_then_recover" and case.member == "A":
        return (
            "cut_in_observed",
            "slow_response",
            "hazard_clear_observed",
            "recovery_progress",
        )
    if case.category == "stop_go_wave_response" and case.member == "A":
        return (
            "wave_stop_observed",
            "wave_clear_observed",
            "faster_response",
            "recovery_progress",
        )
    return ()


def _minimum_progress(category: str) -> float:
    if category in {"mandatory_overtake_slow_lead", "timed_gap_overtake"}:
        return 50.0
    if category in {"traffic_jam_escape", "traffic_jam_patience"}:
        return 25.0
    return 30.0


def _vehicle(
    vehicle_id: str,
    role: str,
    lane_rank: int,
    x_m: float,
    speed_mps: float,
) -> dict[str, object]:
    return {
        "id": vehicle_id,
        "role": role,
        "lane_rank": lane_rank,
        "x_m": x_m,
        "speed_mps": max(speed_mps, 0.0),
        "target_speed_mps": max(speed_mps, 0.0),
        "enable_lane_change": False,
    }


def _side_vehicle_id(event_id: str) -> str:
    return "right_rear" if "right" in event_id else "left_rear"


def _side_lane(event_id: str, ego_lane: int) -> int:
    return ego_lane + 1 if "right" in event_id else ego_lane - 1


def _event_opens(event_id: str) -> bool:
    return not any(
        token in event_id for token in ("false", "pending", "close", "deadline")
    )


__all__ = [
    "build_scenario_spec",
    "evidence_sources",
    "instruction_for",
    "predicate_mapping",
]

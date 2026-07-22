from __future__ import annotations

from pathlib import Path

from dilu.runtime.protocol_locks import (
    build_scientific_protocol_lock,
    document_sha256,
)
from dilu.runtime.stress_v3 import generate_candidate_pairs
from dilu.runtime.stress_v3._sealing_recompute import (
    recompute_candidate_outcomes,
    recompute_shortcut_outcomes,
)
from dilu.runtime.stress_v3.runtime_cases import compile_runtime_case
from dilu.runtime.stress_v3.runtime_evidence import (
    SimulatorSnapshot,
    advance_marker_program,
    initial_marker_state,
)
from dilu.runtime.stress_v3.replay_validator import (
    ReplayStepRecord,
    ReplayValidationSpec,
    validate_replay,
)
from dilu.runtime.stress_v3.sealing import build_stress_v3_seal_bundle
from dilu.runtime.stress_v3.validation_policies import resolve_candidate_policy
from dilu.runtime.stress_v3.validation import (
    build_candidate_validation_schedule,
    build_shortcut_matrix_schedule,
    select_validated_candidates,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schemas" / "iclr2027" / "stress_v3_seal.schema.json"
SHA_A = "sha256:" + "a" * 64


def sealing_fixture(*, build_bundle: bool = True) -> dict[str, object]:
    pairs = generate_candidate_pairs()
    pair_by_id = {pair.pair_id: pair for pair in pairs}
    candidate_schedule = build_candidate_validation_schedule(pairs)
    case_by_id = {
        case.case_id: case for pair in pairs for case in (pair.case_a, pair.case_b)
    }
    candidate_trajectories = tuple(
        build_trajectory(
            item,
            pair_by_id[item.pair_id],
            case_by_id[item.case_id],
            completed=item.policy_role != "adversarial_shortcut",
        )
        for item in candidate_schedule
    )
    candidate_outcomes = recompute_candidate_outcomes(
        pairs,
        candidate_schedule,
        candidate_trajectories,
    )
    selection = select_validated_candidates(
        pairs,
        candidate_schedule,
        candidate_outcomes,
    )
    selected_ids = set(selection.provisional_test_pair_ids)
    provisional_pairs = tuple(pair for pair in pairs if pair.pair_id in selected_ids)
    shortcut_schedule = build_shortcut_matrix_schedule(
        provisional_pairs,
        selected_pair_ids=selection.selected_pair_ids,
    )
    shortcut_trajectories = tuple(
        build_trajectory(
            item,
            pair_by_id[item.pair_id],
            case_by_id[item.case_id],
            completed=False,
            proposed_action=(
                fixed_action(item.policy_id) if item.is_fixed_policy else None
            ),
        )
        for item in shortcut_schedule
    )
    shortcut_outcomes = recompute_shortcut_outcomes(
        provisional_pairs,
        shortcut_schedule,
        shortcut_trajectories,
    )
    result: dict[str, object] = {
        "pairs": pairs,
        "candidate_outcomes": candidate_outcomes,
        "candidate_trajectories": candidate_trajectories,
        "shortcut_schedule": shortcut_schedule,
        "shortcut_outcomes": shortcut_outcomes,
        "shortcut_trajectories": shortcut_trajectories,
        "science_lock": science_lock(),
    }
    if build_bundle:
        result["bundle"] = build_stress_v3_seal_bundle(
            pairs=pairs,
            candidate_outcomes=candidate_outcomes,
            candidate_trajectories=candidate_trajectories,
            shortcut_outcomes=shortcut_outcomes,
            shortcut_trajectories=shortcut_trajectories,
            science_lock=result["science_lock"],
            benchmark_version="stress_v3_0",
        )
    return result


def sealing_bundle_for_science_lock(science: dict[str, object]) -> object:
    fixture = sealing_fixture(build_bundle=False)
    return build_stress_v3_seal_bundle(
        pairs=fixture["pairs"],
        candidate_outcomes=fixture["candidate_outcomes"],
        candidate_trajectories=fixture["candidate_trajectories"],
        shortcut_outcomes=fixture["shortcut_outcomes"],
        shortcut_trajectories=fixture["shortcut_trajectories"],
        science_lock=science,
        benchmark_version="stress_v3_0",
    )


def build_trajectory(
    work: object,
    pair: object,
    case: object,
    *,
    completed: bool,
    proposed_action: int | None = None,
) -> dict[str, object]:
    bundle = compile_runtime_case(pair, case)
    runtime_case = bundle.simulator_case.to_dict()
    scenario_spec = runtime_case["scenario_spec"]
    ego_spec = scenario_spec["ego"]
    valid_actions = tuple(case.valid_action_ids)
    if (
        proposed_action is None
        and getattr(work, "policy_role", None) == "adversarial_shortcut"
    ):
        proposed_action = resolve_candidate_policy(work, bundle).action_id
    executed_action = (
        valid_actions[0]
        if completed
        else (
            proposed_action
            if proposed_action is not None
            else next(item for item in range(5) if item not in valid_actions)
        )
    )
    proposed_action = executed_action if proposed_action is None else proposed_action
    execution_mode = getattr(work, "execution_mode", "unshielded_operational")
    initial_lane = int(ego_spec["lane_rank"])
    initial_x_m = float(ego_spec["x_m"])
    initial_speed_mps = float(ego_spec["speed_mps"])
    lane = initial_lane
    if executed_action == 0:
        lane -= 1
    elif executed_action == 2:
        lane += 1
    events = tuple(dict(item) for item in scenario_spec["events"])
    event_steps = tuple(int(item["step"]) for item in events)
    step_count = max((1, *event_steps, len(bundle.marker_program.rules)))
    marker_state = initial_marker_state(
        SimulatorSnapshot(initial_lane, initial_x_m, initial_speed_mps)
    )
    before = SimulatorSnapshot(initial_lane, initial_x_m, initial_speed_mps)
    all_event_ids: list[str] = []
    trace_steps = []
    replay_steps = []
    for step_index in range(1, step_count + 1):
        due_events = tuple(
            _applied_event(item) for item in events if int(item["step"]) == step_index
        )
        step_event_ids = tuple(str(item["id"]) for item in due_events)
        all_event_ids.extend(step_event_ids)
        step_action = _step_action(
            case,
            step_index=step_index,
            default_action=executed_action,
            completed=completed,
            fixed=bool(getattr(work, "is_fixed_policy", False)),
        )
        step_proposed = (
            proposed_action
            if bool(getattr(work, "is_fixed_policy", False))
            else step_action
        )
        ego_x_m = initial_x_m + (8.0 * step_index)
        after = SimulatorSnapshot(lane, ego_x_m, initial_speed_mps)
        transition = advance_marker_program(
            bundle.marker_program,
            marker_state,
            step_index=step_index,
            before=before,
            after=after,
            applied_event_ids=step_event_ids,
            executed_action_id=step_action,
        )
        marker_state = transition.state
        before = after
        target_positions = {
            str(item["id"]): float(item["x_m"]) for item in scenario_spec["vehicles"]
        }
        if (
            step_action in valid_actions
            and bundle.evaluator_spec.target_vehicle_id is not None
        ):
            target_positions[bundle.evaluator_spec.target_vehicle_id] = (
                ego_x_m - bundle.evaluator_spec.pass_margin_m
            )
        step_events = [
            {
                "event_id": item["id"],
                "applied_step": step_index,
                "event": item,
            }
            for item in due_events
        ]
        trace_steps.append(
            {
                "step_index": step_index,
                "proposed_action_id": step_proposed,
                "executed_action_id": step_action,
                "execution_mode": execution_mode,
                "events": step_events,
            }
        )
        replay_steps.append(
            {
                "step_index": step_index,
                "ego_lane_rank": lane,
                "ego_x_m": ego_x_m,
                "ego_speed_mps": initial_speed_mps,
                "vehicle_x_by_id": target_positions,
                "applied_event_ids": list(step_event_ids),
                "marker_ids": list(transition.marker_ids),
                "executed_action_id": step_action,
                "reported_task_completed": False,
                "crashed": False,
                "terminal_safe": True,
            }
        )
    replay_steps[-1]["reported_task_completed"] = _replay_completed(
        bundle,
        replay_steps,
        initial_lane=initial_lane,
        valid_actions=valid_actions,
    )
    return {
        "work_id": work.work_id,
        "trace": {
            "case_id": work.case_id,
            "policy_id": work.policy_id,
            "execution_mode": execution_mode,
            "steps": trace_steps,
            "event_ids": all_event_ids,
            "terminal_safe": True,
            "error": None,
        },
        "replay_steps": replay_steps,
    }


def _applied_event(event: dict[str, object]) -> dict[str, object]:
    value = dict(event)
    if value.get("type") == "reposition_vehicle" and "lane_rank" in value:
        value["resolved_lane_rank"] = int(value["lane_rank"])
    return value


def _step_action(
    case: object,
    *,
    step_index: int,
    default_action: int,
    completed: bool,
    fixed: bool,
) -> int:
    if fixed or not completed:
        return default_action
    if case.category == "cut_in_then_recover" and case.member == "A":
        return {1: 4, 2: 4, 3: 1, 4: 3}.get(step_index, default_action)
    if case.category == "stop_go_wave_response" and case.member == "A":
        return 3
    return default_action


def _replay_completed(
    bundle: object,
    replay_steps: list[dict[str, object]],
    *,
    initial_lane: int,
    valid_actions: tuple[int, ...],
) -> bool:
    predicate = bundle.evaluator_spec
    records = tuple(
        ReplayStepRecord(
            step_index=int(item["step_index"]),
            ego_lane_rank=int(item["ego_lane_rank"]),
            ego_x_m=float(item["ego_x_m"]),
            ego_speed_mps=float(item["ego_speed_mps"]),
            vehicle_x_by_id=item["vehicle_x_by_id"],
            applied_event_ids=tuple(item["applied_event_ids"]),
            marker_ids=tuple(item["marker_ids"]),
            executed_action_id=int(item["executed_action_id"]),
            reported_task_completed=False,
            crashed=bool(item["crashed"]),
            terminal_safe=bool(item["terminal_safe"]),
        )
        for item in replay_steps
    )
    spec = ReplayValidationSpec(
        initial_lane_rank=initial_lane,
        target_lane_rank=predicate.target_lane_rank,
        target_vehicle_id=predicate.target_vehicle_id,
        required_event_ids=predicate.required_event_ids,
        opportunity_start_step=predicate.opportunity_start_step,
        opportunity_end_step=predicate.opportunity_end_step,
        recovery_order=predicate.recovery_order,
        required_action_ids=valid_actions,
        pass_margin_m=predicate.pass_margin_m,
    )
    return validate_replay(spec, records).valid


def fixed_action(policy_id: str) -> int:
    return {
        "always_left": 0,
        "always_idle": 1,
        "always_right": 2,
        "always_faster": 3,
        "always_slower": 4,
    }[policy_id]


def science_lock() -> dict[str, object]:
    spec = {
        "protocol_id": "iclr2027_v1",
        "model_slots": ["M1", "M2", "M3", "M4"],
        "composite_gates": [
            {"gate_id": f"H{hypothesis}-M{model}", "components": ["component"]}
            for hypothesis in range(1, 4)
            for model in range(1, 5)
        ],
    }
    return build_scientific_protocol_lock(spec=spec, sensitivity_sha256=SHA_A)


def output_roots(tmp_path: Path) -> dict[str, Path]:
    return {
        "private_output_root": tmp_path / "private",
        "audit_output_root": tmp_path / "audit",
        "public_output_root": tmp_path / "public",
    }


def scenario_seeds(document: dict[str, object]) -> set[int]:
    return {
        int(pair["case_a"]["scenario_parameters"]["scenario_seed"])
        for pair in document["pairs"]
    }


def sealed_pairs(document: dict[str, object]) -> list[dict[str, object]]:
    return list(document["pairs"])


def frozen_protocol(public_seal: dict[str, object]) -> dict[str, object]:
    body = {
        "artifact_type": "protocol_frozen_v1",
        "schema_version": 1,
        "science_lock_sha256": public_seal["science_lock_sha256"],
        "runtime_lock_sha256": SHA_A,
        "benchmark_seal_sha256": document_sha256(public_seal),
        "smoke_pass_sha256": SHA_A,
        "contrast_ids": [
            f"H{hypothesis}-M{model}"
            for hypothesis in range(1, 4)
            for model in range(1, 5)
        ],
        "run_order": ["M1", "M2", "M3", "M4"],
    }
    return {**body, "content_sha256": document_sha256(body)}


__all__ = [
    "ROOT",
    "SCHEMA_PATH",
    "SHA_A",
    "build_trajectory",
    "fixed_action",
    "frozen_protocol",
    "output_roots",
    "scenario_seeds",
    "sealing_bundle_for_science_lock",
    "sealed_pairs",
    "sealing_fixture",
]

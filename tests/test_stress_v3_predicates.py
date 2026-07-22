from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

from dilu.runtime.stress_v3.predicates import (
    StressV3EpisodeEvaluator,
    StressV3PredicateResult,
    StressV3PredicateSpec,
    TemporalEvidenceLedger,
    TemporalStepEvidence,
)
from dilu.runtime.task_benchmark import (
    BenchmarkEpisodeEvaluator,
    build_benchmark_case_set_fingerprint,
    load_benchmark_case_set,
)


def test_opposite_direction_cannot_complete() -> None:
    spec = _spec(recovery_order=())
    wrong_direction = _evaluate(
        spec,
        _step(2, transition=(1, 2), passed=("lead-001",), events=("gap-open",)),
    )
    assert not wrong_direction.target_transition_satisfied
    assert not wrong_direction.task_completed


def test_non_target_transition_and_wrong_lead_do_not_complete() -> None:
    spec = _spec(recovery_order=())
    non_target = _evaluate(
        spec,
        _step(2, transition=(1, 2), passed=("lead-001",), events=("gap-open",)),
    )
    wrong_lead = _evaluate(
        spec,
        _step(2, transition=(1, 0), passed=("other-lead",), events=("gap-open",)),
    )
    assert not non_target.target_transition_satisfied
    assert not wrong_lead.target_pass_satisfied
    assert not non_target.task_completed
    assert not wrong_lead.task_completed

    correct = _evaluate(
        spec,
        _step(3, transition=(1, 0), passed=("lead-001",), events=("gap-open",)),
    )
    assert correct.target_transition_satisfied
    assert correct.target_pass_satisfied
    assert correct.task_completed


def test_maneuver_must_be_inside_inclusive_validated_window() -> None:
    spec = _spec(recovery_order=(), target_vehicle_id=None, required_events=())

    assert not _evaluate(spec, _step(1, transition=(1, 0))).opportunity_satisfied
    assert _evaluate(spec, _step(2, transition=(1, 0))).opportunity_satisfied
    assert _evaluate(spec, _step(4, transition=(1, 0))).opportunity_satisfied
    assert not _evaluate(spec, _step(5, transition=(1, 0))).opportunity_satisfied


def test_recovery_cannot_precede_hazard_event() -> None:
    spec = _spec(
        target_lane_rank=None,
        target_vehicle_id=None,
        required_events=(),
        recovery_order=("hazard", "response", "clear", "recovery"),
    )
    recovery_first = _evaluate(
        spec,
        _step(1, markers=("recovery",)),
        _step(2, markers=("hazard",)),
        _step(3, markers=("response",)),
        _step(4, markers=("clear",)),
    )
    before_clear = _evaluate(
        spec,
        _step(1, markers=("hazard",)),
        _step(2, markers=("response", "recovery")),
        _step(3, markers=("clear",)),
    )
    ordered = _evaluate(
        spec,
        _step(1, markers=("hazard",)),
        _step(2, markers=("response",)),
        _step(3, markers=("clear",)),
        _step(4, markers=("recovery",)),
    )

    assert not recovery_first.recovery_order_satisfied
    assert not before_clear.recovery_order_satisfied
    assert ordered.recovery_order_satisfied
    assert ordered.task_completed


def test_required_events_match_identifiers_not_any_event() -> None:
    spec = _spec(
        target_lane_rank=None,
        target_vehicle_id=None,
        recovery_order=(),
        required_events=("cut-in", "hazard-clear"),
    )
    unrelated = _evaluate(spec, _step(1, events=("some-event", "hazard-clear")))
    exact = _evaluate(spec, _step(1, events=("cut-in", "hazard-clear")))
    assert not unrelated.required_events_satisfied
    assert not unrelated.task_completed
    assert exact.required_events_satisfied
    assert exact.task_completed


def test_passive_trap_uses_executed_transition() -> None:
    spec = _spec(
        target_vehicle_id=None,
        required_events=(),
        recovery_order=(),
        min_progress_m=20.0,
        passive_trap=True,
    )
    non_executed = _evaluate(
        spec,
        TemporalStepEvidence(
            step_index=2,
            proposed_action_id=0,
            parsed_action_id=0,
            final_action_id=1,
            executed_action_id=1,
            fallback_used=True,
            shield_overridden=True,
            progress_m=0.0,
        ),
    )
    executed = _evaluate(spec, _step(3, transition=(1, 0), progress_m=21.0))
    assert not non_executed.passive_trap_escaped
    assert non_executed.passive_trap_failed
    assert executed.passive_trap_escaped


def test_ledger_rejects_time_reversal_and_duplicate_evidence_ids() -> None:
    ledger = TemporalEvidenceLedger().append(_step(2, events=("event-a",)))
    try:
        ledger.append(_step(1))
    except ValueError as error:
        assert "nondecreasing" in str(error)
    else:
        raise AssertionError("Time reversal must fail.")

    try:
        _step(1, events=("event-a", "event-a"))
    except ValueError as error:
        assert "unique" in str(error)
    else:
        raise AssertionError("Duplicate event evidence must fail.")


def test_runtime_adapter_preserves_runner_action_stages() -> None:
    env = _Env()
    evaluator = StressV3EpisodeEvaluator(_v3_case(), env)
    evaluator.update(
        env,
        step_idx=1,
        step_metrics={},
        crashed=False,
        action_context={
            "shield_proposed_action_id": 0,
            "shield_fallback_modified_action_id": 1,
            "shield_executed_action_id": 2,
            "fallback_reason": "strict_parse_failed",
            "benchmark_event_ids": ["gap-open"],
        },
    )

    evidence = evaluator.ledger.steps[0]
    assert evidence.proposed_action_id == 0
    assert evidence.final_action_id == 2
    assert evidence.executed_action_id == 2
    assert evidence.fallback_used
    assert evidence.shield_overridden


def test_incomplete_episode_reports_task_failure_not_normal_stop_reason() -> None:
    evaluator = StressV3EpisodeEvaluator(_v3_case(), _Env())

    result = evaluator.finalize(crashed=False, episode_stop_reason="completed")

    assert not result["task_completed"]
    assert result["benchmark_failure_reason"] == "task_not_completed"


def test_task_benchmark_routes_only_explicit_v3_and_fingerprints_v3_fields() -> None:
    env = _Env()
    v3_case = _v3_case()
    evaluator = BenchmarkEpisodeEvaluator(v3_case, env)
    assert isinstance(evaluator, StressV3EpisodeEvaluator)

    legacy = deepcopy(v3_case)
    legacy.pop("stress_v3")
    legacy_evaluator = BenchmarkEpisodeEvaluator(legacy, env)
    assert type(legacy_evaluator) is BenchmarkEpisodeEvaluator

    case_set = {
        "benchmark_name": "stress_v3_fixture",
        "version": "3.0",
        "target_env_id": "highway-v0",
        "scenario_family": "highway",
        "categories": [v3_case["category"]],
        "cases": [v3_case],
    }
    first = build_benchmark_case_set_fingerprint(case_set)
    changed = deepcopy(case_set)
    changed["cases"][0]["stress_v3"]["pair_id"] = "pair-changed"
    assert build_benchmark_case_set_fingerprint(changed) != first


def test_case_loader_preserves_complete_stress_v3_metadata(tmp_path: Path) -> None:
    v3_case = _v3_case()
    case_set_path = tmp_path / "cases.json"
    case_set_path.write_text(
        json.dumps(
            {
                "benchmark_name": "stress_v3_fixture",
                "version": "3.0",
                "target_env_id": "highway-v0",
                "cases": [v3_case],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_benchmark_case_set(str(case_set_path))

    assert loaded["cases"][0]["stress_v3"] == v3_case["stress_v3"]


def _evaluate(
    spec: StressV3PredicateSpec,
    *steps: TemporalStepEvidence,
) -> StressV3PredicateResult:
    evaluator = StressV3EpisodeEvaluator.from_spec(spec)
    for step in steps:
        evaluator.record_step(step)
    return evaluator.evaluate()


def _spec(
    *,
    target_lane_rank: int | None = 0,
    target_vehicle_id: str | None = "lead-001",
    required_events: tuple[str, ...] = ("gap-open",),
    recovery_order: tuple[str, ...] = ("hazard", "response", "clear", "recovery"),
    min_progress_m: float = 0.0,
    passive_trap: bool = False,
) -> StressV3PredicateSpec:
    return StressV3PredicateSpec(
        target_lane_rank=target_lane_rank,
        target_vehicle_id=target_vehicle_id,
        required_event_ids=required_events,
        opportunity_start_step=2 if target_lane_rank is not None else None,
        opportunity_end_step=4 if target_lane_rank is not None else None,
        recovery_order=recovery_order,
        min_progress_m=min_progress_m,
        passive_trap=passive_trap,
    )


def _step(
    step_index: int,
    *,
    transition: tuple[int, int] | None = None,
    passed: tuple[str, ...] = (),
    events: tuple[str, ...] = (),
    markers: tuple[str, ...] = (),
    progress_m: float = 0.0,
) -> TemporalStepEvidence:
    return TemporalStepEvidence(
        step_index=step_index,
        executed_lane_from=None if transition is None else transition[0],
        executed_lane_to=None if transition is None else transition[1],
        passed_vehicle_ids=passed,
        applied_event_ids=events,
        marker_ids=markers,
        progress_m=progress_m,
    )


def _v3_case() -> dict[str, object]:
    return {
        "case_id": "case-v3-a",
        "category": "mandatory_overtake_slow_lead",
        "instruction": "Pass the named lead using the safe opening.",
        "seed": 7,
        "time_limit_sec": 8.0,
        "difficulty": "hard",
        "case_group": "pair-v3",
        "env_overrides": {},
        "success_criteria": {},
        "scenario_spec": {},
        "stress_v3": {
            "artifact_type": "stress_v3_case_v1",
            "pair_id": "pair-v3",
            "template_id": "mandatory_overtake_slow_lead",
            "member": "A",
            "decision_snapshot_key": {
                "pair_id": "pair-v3",
                "decision_snapshot_id": "snapshot-v3",
                "nuisance_state_hash": "sha256:" + "a" * 64,
                "shared_prefix_hash": "sha256:" + "b" * 64,
            },
            "valid_action_ids": [0],
            "valid_semantic_labels": ["LEFT"],
            "predicate": {
                "target_lane_rank": 0,
                "target_vehicle_id": "lead-001",
                "required_event_ids": ["gap-open"],
                "opportunity_start_step": 2,
                "opportunity_end_step": 4,
                "recovery_order": [],
                "min_progress_m": 0.0,
                "passive_trap": True,
            },
        },
    }


class _Vehicle:
    lane_index = ("a", "b", 1)
    position = (0.0, 0.0)
    speed = 20.0


class _Env:
    def __init__(self) -> None:
        self.unwrapped = SimpleNamespace(
            vehicle=_Vehicle(),
            road=_Road(),
            config={"policy_frequency": 1},
            spec=SimpleNamespace(id="highway-v0"),
        )


class _Road:
    vehicles: tuple[object, ...] = ()

    @staticmethod
    def neighbour_vehicles(
        vehicle: object,
        lane_index: object,
    ) -> tuple[None, None]:
        del vehicle, lane_index
        return None, None

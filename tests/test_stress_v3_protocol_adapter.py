from __future__ import annotations

from types import SimpleNamespace

import pytest

import evaluate_non_llm_baselines as baseline_runner
from dilu.runtime.non_llm_baselines import BaselineDecision, BaselinePolicy
from dilu.runtime.stress_v3.generator import generate_candidate_pairs
from dilu.runtime.stress_v3.oracles import (
    ObservableOracleConfig,
    ObservableStateOracle,
    PrivilegedEvent,
    PrivilegedEventOracle,
    PrivilegedEventPlan,
)
from dilu.runtime.stress_v3.schema import IntentLabel
from dilu.runtime.stress_v3.runtime_cases import compile_runtime_cases
from dilu.runtime.stress_v3.runtime_evidence import StressV3RuntimeEvidenceAdapter
from dilu.runtime.stress_v3.validation import (
    OracleBaselinePolicyAdapter,
    OraclePolicyProtocolAdapter,
)


def test_protocol_adapter_preserves_actions_and_complete_events() -> None:
    adapter = OraclePolicyProtocolAdapter(
        case_id="case-a",
        policy_id="observable_oracle_v1",
        execution_mode="shielded",
    )
    event = {
        "event_id": "gap_open",
        "event_type": "lane_opening",
        "target": {"lane_rank": 0, "vehicle_id": "lead"},
        "parameters": [1, 2, 3],
    }

    adapter.record_step(
        step_index=1,
        proposed_action_id=0,
        executed_action_id=1,
        execution_mode="shielded",
        event_records=(event,),
        event_ids=("gap_open",),
    )
    trace = adapter.finalize(terminal_safe=True, error=None)
    payload = trace.to_dict()

    assert payload["steps"][0]["proposed_action_id"] == 0
    assert payload["steps"][0]["executed_action_id"] == 1
    assert payload["steps"][0]["events"][0]["event"] == event
    assert payload["event_ids"] == ["gap_open"]

    with pytest.raises(ValueError, match="already finalized"):
        adapter.record_step(
            step_index=2,
            proposed_action_id=1,
            executed_action_id=1,
            execution_mode="shielded",
            event_records=(),
            event_ids=(),
        )


def test_protocol_adapter_rejects_incomplete_event_evidence() -> None:
    adapter = OraclePolicyProtocolAdapter(
        case_id="case-a",
        policy_id="observable_oracle_v1",
        execution_mode="unshielded_operational",
    )

    with pytest.raises(ValueError, match="Event IDs do not match"):
        adapter.record_step(
            step_index=1,
            proposed_action_id=1,
            executed_action_id=1,
            execution_mode="unshielded_operational",
            event_records=({"event_id": "gap_open"},),
            event_ids=(),
        )


def test_baseline_adapter_executes_observable_and_privileged_policies() -> None:
    observable = ObservableStateOracle(ObservableOracleConfig(seed=17))
    ego = _vehicle(lane_rank=1, x_m=0.0, speed_mps=22.0)
    lead = _vehicle(
        lane_rank=1,
        x_m=7.0,
        speed_mps=5.0,
        track_id="lead",
    )
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(
            vehicle=ego,
            road=SimpleNamespace(vehicles=[ego, lead]),
        )
    )
    observable_policy = OracleBaselinePolicyAdapter(observable)

    observed = observable_policy.decide(env, {}, 1)

    assert observed.action_id == 4
    assert observed.metadata["oracle_semantic_label"] == "SLOWER"
    assert not observed.metadata["oracle_uses_future_events"]
    reference = PrivilegedEventOracle(ObservableOracleConfig(seed=19)).decide(
        {
            "snapshot_schema": "stress_v3_observable_snapshot_v1",
            "decision_index": 0,
            "ego": {"lane_rank": 1, "x_m": 0.0, "speed_mps": 22.0},
            "vehicles": [
                {
                    "track_id": "lead",
                    "lane_rank": 1,
                    "x_m": 7.0,
                    "speed_mps": 5.0,
                }
            ],
        },
        PrivilegedEventPlan(
            events=(PrivilegedEvent("resume", 2, 3, IntentLabel.FASTER),)
        ),
    )
    privileged_policy = OracleBaselinePolicyAdapter(reference)

    assert privileged_policy.decide(env, {}, 1).action_id == 4
    assert privileged_policy.decide(env, {}, 3).action_id == 3
    assert privileged_policy.spec.uses_future_events


def test_non_llm_runner_protocol_trace_is_explicit_and_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event = {
        "id": "gap_open",
        "type": "set_lane",
        "vehicle_id": "lead",
        "lane_rank": 0,
    }
    monkeypatch.setattr(
        baseline_runner,
        "build_case_env_config",
        lambda *_args, **_kwargs: ({"dummy-v0": {}}, {}),
    )
    monkeypatch.setattr(
        baseline_runner,
        "benchmark_max_steps",
        lambda *_args, **_kwargs: 1,
    )
    monkeypatch.setattr(
        baseline_runner.gym,
        "make",
        lambda *_args, **_kwargs: _RunnerEnvironment(),
    )
    monkeypatch.setattr(
        baseline_runner,
        "apply_highway_scenario_spec",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(
        baseline_runner,
        "apply_highway_scenario_events",
        lambda *_args, **_kwargs: {
            "benchmark_events_applied": True,
            "benchmark_event_ids": ["gap_open"],
            "benchmark_event_types": ["set_lane"],
            "benchmark_event_step": 1,
            "benchmark_events": [event],
        },
    )
    monkeypatch.setattr(
        baseline_runner,
        "BenchmarkEpisodeEvaluator",
        _RunnerEvaluator,
    )
    monkeypatch.setattr(
        baseline_runner,
        "EnvScenario",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        baseline_runner,
        "traffic_metrics",
        lambda *_args, **_kwargs: {"ego_speed_mps": 20.0},
    )
    monkeypatch.setattr(
        baseline_runner,
        "augment_behavior_aware_benchmark_episode",
        lambda episode: episode,
    )
    monkeypatch.setattr(
        baseline_runner,
        "compute_split_scores_for_episode",
        lambda episode: episode,
    )
    policy = BaselinePolicy("idle_always", {})
    adapter = OraclePolicyProtocolAdapter(
        case_id="case-a",
        policy_id=policy.name,
        execution_mode="unshielded_operational",
    )
    kwargs = {
        "config": {"simulation_duration": 1},
        "env_config_map": {"dummy-v0": {}},
        "env_type": "dummy-v0",
        "case": {"case_id": "case-a", "category": "test", "seed": 7},
        "policy": policy,
        "safety_shields_enabled": False,
    }

    traced = baseline_runner.run_baseline_episode(
        **kwargs,
        stress_v3_protocol_adapter=adapter,
    )
    untraced = baseline_runner.run_baseline_episode(**kwargs)

    trace = traced["stress_v3_protocol_trace"]
    assert trace["steps"][0]["proposed_action_id"] == 1
    assert trace["steps"][0]["executed_action_id"] == 1
    assert trace["steps"][0]["events"][0]["event"] == event
    assert "stress_v3_protocol_trace" not in untraced


def test_runtime_bundle_hides_privileged_case_and_injects_observed_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = next(
        item
        for item in compile_runtime_cases(generate_candidate_pairs())
        if item.simulator_case.category == "cut_in_then_recover"
        and item.simulator_case.case_id.endswith("-a")
    )
    policy = _CapturingPolicy(actions=(4, 4))
    evidence_adapter = StressV3RuntimeEvidenceAdapter(
        case_id=bundle.simulator_case.case_id,
        policy_id=policy.name,
        execution_mode="unshielded_operational",
    )
    contexts: list[dict[str, object]] = []
    monkeypatch.setattr(
        baseline_runner,
        "build_case_env_config",
        lambda *_args, **_kwargs: ({"dummy-v0": {}}, {}),
    )
    monkeypatch.setattr(
        baseline_runner,
        "benchmark_max_steps",
        lambda *_args, **_kwargs: 2,
    )
    monkeypatch.setattr(
        baseline_runner.gym,
        "make",
        lambda *_args, **_kwargs: _TwoStepRunnerEnvironment(),
    )
    monkeypatch.setattr(
        baseline_runner,
        "apply_highway_scenario_spec",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(
        baseline_runner,
        "apply_highway_scenario_events",
        lambda _env, _case, *, step_idx, **_kwargs: {
            "benchmark_events_applied": step_idx == 1,
            "benchmark_event_ids": ["cut_in"] if step_idx == 1 else [],
            "benchmark_event_types": ["reposition_vehicle"] if step_idx == 1 else [],
            "benchmark_event_step": step_idx,
            "benchmark_events": (
                [{"id": "cut_in", "type": "reposition_vehicle"}]
                if step_idx == 1
                else []
            ),
        },
    )
    monkeypatch.setattr(
        baseline_runner,
        "BenchmarkEpisodeEvaluator",
        lambda *_args, **_kwargs: _ContextEvaluator(contexts),
    )
    monkeypatch.setattr(
        baseline_runner,
        "EnvScenario",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        baseline_runner,
        "traffic_metrics",
        lambda *_args, **_kwargs: {"ego_speed_mps": 20.0},
    )
    monkeypatch.setattr(
        baseline_runner,
        "augment_behavior_aware_benchmark_episode",
        lambda episode: episode,
    )
    monkeypatch.setattr(
        baseline_runner,
        "compute_split_scores_for_episode",
        lambda episode: episode,
    )

    episode = baseline_runner.run_baseline_episode(
        config={"simulation_duration": 1},
        env_config_map={"dummy-v0": {}},
        env_type="dummy-v0",
        case=bundle.simulator_case.to_dict(),
        policy=policy,
        safety_shields_enabled=False,
        stress_v3_runtime_bundle=bundle,
        stress_v3_evidence_adapter=evidence_adapter,
        stress_v3_work_id="candidate|observable|cut-in-a",
    )

    assert episode["error"] is None
    assert policy.case_views == [
        {"episode_id": bundle.simulator_case.case_id},
        {"episode_id": bundle.simulator_case.case_id},
    ]
    assert contexts[0]["stress_v3_marker_ids"] == ["cut_in_observed"]
    assert contexts[1]["stress_v3_marker_ids"] == ["slow_response"]
    trajectory = episode["stress_v3_trajectory"]
    assert trajectory["work_id"] == "candidate|observable|cut-in-a"
    assert trajectory["replay_steps"][0]["marker_ids"] == ["cut_in_observed"]
    assert trajectory["replay_steps"][1]["marker_ids"] == ["slow_response"]


def _vehicle(
    *,
    lane_rank: int,
    x_m: float,
    speed_mps: float,
    track_id: str | None = None,
) -> SimpleNamespace:
    vehicle = SimpleNamespace(
        lane_index=("0", "1", lane_rank),
        position=(x_m, 0.0),
        speed=speed_mps,
    )
    if track_id is not None:
        vehicle.dilu_benchmark_id = track_id
    return vehicle


class _RunnerEnvironment:
    def __init__(self) -> None:
        self.vehicle = _vehicle(lane_rank=1, x_m=0.0, speed_mps=20.0)
        self.road = SimpleNamespace(vehicles=[self.vehicle])
        self.config = {"lanes_count": 3}
        self.unwrapped = self

    def configure(self, _config: object) -> None:
        return None

    def reset(self, *, seed: int) -> tuple[dict[str, object], dict[str, object]]:
        return {}, {"seed": seed}

    def get_available_actions(self) -> list[int]:
        return [0, 1, 2, 3, 4]

    def step(
        self,
        _action: object,
    ) -> tuple[dict[str, object], float, bool, bool, dict[str, object]]:
        return {}, 0.0, True, False, {"crashed": False}

    def close(self) -> None:
        return None


class _RunnerEvaluator:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        self.steps = 0

    def update(self, *_args: object, **_kwargs: object) -> None:
        self.steps += 1

    def finalize(self, **_kwargs: object) -> dict[str, bool]:
        return {"task_completed": self.steps == 1}


class _CapturingPolicy:
    def __init__(self, *, actions: tuple[int, ...]) -> None:
        self.name = "capturing_policy"
        self.spec = BaselinePolicy("idle_always", {}).spec
        self.target_speed = 0.0
        self.actions = actions
        self.case_views: list[dict[str, object]] = []

    @property
    def control_mode(self) -> str:
        return self.spec.control_mode

    def decide(
        self,
        _env: object,
        case: dict[str, object],
        step_idx: int,
        _rng: object,
    ) -> BaselineDecision:
        self.case_views.append(dict(case))
        return BaselineDecision(
            action_id=self.actions[step_idx - 1],
            reason="fixture_action",
            metadata={},
        )


class _TwoStepRunnerEnvironment(_RunnerEnvironment):
    def __init__(self) -> None:
        super().__init__()
        self._steps = 0

    def step(
        self,
        _action: object,
    ) -> tuple[dict[str, object], float, bool, bool, dict[str, object]]:
        self._steps += 1
        self.vehicle.position = (float(self.vehicle.position[0]) + 4.0, 0.0)
        return {}, 0.0, self._steps == 2, False, {"crashed": False}


class _ContextEvaluator:
    def __init__(self, contexts: list[dict[str, object]]) -> None:
        self._contexts = contexts

    def update(self, *_args: object, **kwargs: object) -> None:
        self._contexts.append(dict(kwargs["action_context"]))

    def finalize(self, **_kwargs: object) -> dict[str, bool]:
        return {"task_completed": True}

"""Phase 0a criticality measurement helpers (plan Task 8)."""

from __future__ import annotations

import numpy as np

from dilu.traffic.criticality_report import POLICIES, background_case, policy_action, summarize_labels
from dilu.traffic.oracle import BranchOutcome, DecisionLabel, classify
from dilu.traffic.stepper import CaseStepper, available_action_ids
from tests.traffic_support import V3_ENV_MAP


def _outcome(action: int, value: float, safe: bool = True) -> BranchOutcome:
    return BranchOutcome(action, True, not safe, 5.0 if safe else 0.0, value, 0.0, 0, value if safe else value - 1000.0, safe)


def synthetic_label(*, idle_value: float, best_value: float, unsafe_action: int | None = None) -> DecisionLabel:
    outcomes = tuple(
        _outcome(a, best_value if a == 0 else idle_value, safe=(a != unsafe_action)) for a in range(5)
    )
    label, idle_suboptimal = classify(outcomes, 20.0)
    best = max(outcomes, key=lambda o: o.value)
    return DecisionLabel(0, outcomes, label, idle_suboptimal, best.action, best.value)


def synthetic_labels(*, safety: int, efficiency: int, free: int) -> list[DecisionLabel]:
    return (
        [synthetic_label(idle_value=100.0, best_value=100.0, unsafe_action=3) for _ in range(safety)]
        + [synthetic_label(idle_value=100.0, best_value=125.0) for _ in range(efficiency)]
        + [synthetic_label(idle_value=100.0, best_value=100.0) for _ in range(free)]
    )


def test_summary_counts_critical_decisions_per_minute() -> None:
    labels = synthetic_labels(safety=3, efficiency=3, free=54)
    summary = summarize_labels(labels, chosen=[1] * 60)
    assert summary["n_decisions"] == 60
    assert summary["by_delta"][20.0]["critical_per_min"] == 6.0


def test_reclassification_follows_delta() -> None:
    label = synthetic_label(idle_value=100.0, best_value=115.0)
    summary = summarize_labels([label], chosen=[1])
    assert summary["by_delta"][10.0]["label_counts"]["efficiency_critical"] == 1
    assert summary["by_delta"][20.0]["label_counts"]["free"] == 1


def test_each_policy_returns_an_available_action_on_v3_traffic() -> None:
    case = background_case(band="moderate", traffic_seed=1)
    stepper = CaseStepper.start(case, env_config_map=V3_ENV_MAP)
    for name in POLICIES:
        action = policy_action(name, stepper.env, case, 1, np.random.default_rng(0), stepper=stepper)
        assert action in available_action_ids(stepper.env)


def test_idle_is_never_a_correct_deviation() -> None:
    # Review I1: IDLE unsafe by TTC but collision-free stays within delta on value and was credited.
    outcomes = tuple(
        BranchOutcome(a, True, False, 0.5 if a == 1 else 5.0, 100.0, 0.0, 0, 100.0, a != 1) for a in range(5)
    )
    label_name, idle_suboptimal = classify(outcomes, 20.0)
    label = DecisionLabel(0, outcomes, label_name, idle_suboptimal, 0, 100.0)
    assert idle_suboptimal is True
    assert summarize_labels([label], chosen=[1])["correct_deviation_rate_on_idle_suboptimal"] == 0.0


def test_oracle_policy_picks_the_best_action() -> None:
    from tests.traffic_support import stepper_with

    s = stepper_with(
        ego_lane_from_left=2,
        ego_x_m=100.0,
        ego_speed_mps=25.0,
        npcs=[dict(lane_from_left=2, x_m=125.0, speed_mps=10.0, target_speed_mps=0.0)],
    )
    assert "oracle" in POLICIES
    action = policy_action("oracle", s.env, {}, 1, np.random.default_rng(0), stepper=s)
    assert action == 0


def test_custom_density_band_names_resolve() -> None:
    from dilu.traffic.criticality_report import band_density

    assert band_density("moderate") == 18.5
    assert band_density("d22.5") == 22.5
    case = background_case(band="d25", traffic_seed=3)
    assert case["scenario_spec"]["traffic"]["density_veh_per_km_per_lane"] == 25.0

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

from dilu.runtime.protocol_locks import build_scientific_protocol_lock
from dilu.runtime.non_llm_baselines import DISCRETE_CONTROL_MODE
from dilu.runtime.stress_v3._category_contracts import CATEGORY_CONTRACTS
from dilu.runtime.stress_v3 import validation_policies
from dilu.runtime.stress_v3.generator import generate_candidate_pairs
from dilu.runtime.stress_v3.validation_campaign import build_candidate_campaign_plan
from dilu.runtime.stress_v3.validation import (
    build_candidate_validation_schedule,
    select_validated_candidates,
)
from tests.stress_v3_sealing_support import sealing_fixture


def test_validation_policy_module_exists() -> None:
    assert (
        importlib.util.find_spec("dilu.runtime.stress_v3.validation_policies")
        is not None
    )


def test_all_candidate_work_items_resolve_to_the_frozen_policy_identity() -> None:
    plan = build_candidate_campaign_plan(
        pairs=generate_candidate_pairs(),
        science_lock=_science_lock(),
    )
    bundle_by_case = {
        item.simulator_case.case_id: item for item in plan.runtime_bundles
    }
    contracts = {item.category: item for item in CATEGORY_CONTRACTS}

    for work in plan.schedule:
        policy = validation_policies.resolve_candidate_policy(
            work, bundle_by_case[work.case_id]
        )
        assert policy.name == work.policy_id
        assert policy.control_mode == DISCRETE_CONTROL_MODE
        assert policy.spec.uses_future_events == (
            work.policy_role == "privileged_oracle"
        )
        if work.policy_role == "adversarial_shortcut":
            decision = policy.decide(_Env(), {"episode_id": work.case_id}, 1, None)
            assert decision.action_id == contracts[work.category].valid_action_set_a[0]


def test_resolved_shortcut_trace_is_recomputed_as_a_pair_level_negative_control() -> (
    None
):
    fixture = sealing_fixture(build_bundle=False)
    pairs = fixture["pairs"]
    schedule = build_candidate_validation_schedule(pairs)
    target_pair = pairs[0]
    target_work = tuple(
        item
        for item in schedule
        if item.pair_id == target_pair.pair_id
        and item.policy_role == "adversarial_shortcut"
    )
    trajectory_by_id = {
        item["work_id"]: item for item in fixture["candidate_trajectories"]
    }
    plan = build_candidate_campaign_plan(pairs=pairs, science_lock=_science_lock())
    bundle_by_case = {
        item.simulator_case.case_id: item for item in plan.runtime_bundles
    }
    for work in target_work:
        policy = validation_policies.resolve_candidate_policy(
            work,
            bundle_by_case[work.case_id],
        )
        recorded = trajectory_by_id[work.work_id]["trace"]["steps"][0]
        assert recorded["proposed_action_id"] == policy.action_id

    selection = select_validated_candidates(
        pairs,
        schedule,
        fixture["candidate_outcomes"],
    )
    audit = next(
        item for item in selection.pair_audits if item.pair_id == target_pair.pair_id
    )

    assert selection.valid
    assert dict(audit.gate_results)["candidate_shortcut_rejected"] is True


def _science_lock() -> dict[str, object]:
    spec = {
        "protocol_id": "iclr2027_v1",
        "model_slots": ["M1", "M2", "M3", "M4"],
        "composite_gates": [
            {"gate_id": f"H{hypothesis}-M{model}", "components": ["component"]}
            for hypothesis in range(1, 4)
            for model in range(1, 5)
        ],
    }
    return build_scientific_protocol_lock(
        spec=spec,
        sensitivity_sha256="sha256:" + "a" * 64,
    )


class _Env:
    unwrapped = SimpleNamespace()

    @staticmethod
    def get_available_actions() -> list[int]:
        return [0, 1, 2, 3, 4]

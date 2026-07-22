"""Resolve frozen non-LLM policies for Stress V3 validation work items."""

from __future__ import annotations

import random
from typing import Any

from ..non_llm_baselines import (
    DISCRETE_CONTROL_MODE,
    BaselineDecision,
    BaselineSpec,
)
from ._category_contracts import CATEGORY_CONTRACTS
from ._oracle_policy_adapter import OracleBaselinePolicyAdapter
from ._validation_models import CandidateValidationWorkItem
from .oracles import (
    ObservableOracleConfig,
    ObservableStateOracle,
    PrivilegedEvent,
    PrivilegedEventOracle,
    PrivilegedEventPlan,
)
from .runtime_cases import StressV3RuntimeBundle
from .schema import IntentLabel
from .snapshots import capture_observable_snapshot


_INTENT_BY_ACTION = {
    0: IntentLabel.LEFT,
    1: IntentLabel.IDLE,
    2: IntentLabel.RIGHT,
    3: IntentLabel.FASTER,
    4: IntentLabel.SLOWER,
}
_CONTRACT_BY_CATEGORY = {item.category: item for item in CATEGORY_CONTRACTS}


class CandidateShortcutPolicy:
    def __init__(self, *, policy_id: str, action_id: int) -> None:
        if action_id not in range(5):
            raise ValueError("Candidate shortcut action must be canonical.")
        self.name = policy_id
        self.action_id = action_id
        self.target_speed = 0.0
        self.spec = BaselineSpec(
            name=policy_id,
            level=3,
            family="stress_v3_candidate_shortcut",
            control_mode=DISCRETE_CONTROL_MODE,
        )

    @property
    def control_mode(self) -> str:
        return self.spec.control_mode

    def decide(
        self,
        env: Any,
        case: dict[str, Any],
        step_idx: int,
        rng: random.Random | None = None,
    ) -> BaselineDecision:
        del env, case, step_idx, rng
        return BaselineDecision(
            action_id=self.action_id,
            reason=f"candidate_shortcut:{self.name}",
            metadata={"candidate_shortcut_policy": self.name},
        )


def resolve_candidate_policy(
    work: CandidateValidationWorkItem,
    bundle: StressV3RuntimeBundle,
) -> OracleBaselinePolicyAdapter | CandidateShortcutPolicy:
    if not isinstance(work, CandidateValidationWorkItem):
        raise ValueError("Candidate policy resolution requires a work item.")
    if not isinstance(bundle, StressV3RuntimeBundle):
        raise ValueError("Candidate policy resolution requires a runtime bundle.")
    if work.case_id != bundle.simulator_case.case_id:
        raise ValueError("Candidate policy case ownership drifted.")
    if work.execution_mode != "unshielded_operational":
        raise ValueError("Candidate policy execution mode drifted.")
    if work.policy_role == "observable_oracle":
        oracle = ObservableStateOracle(
            ObservableOracleConfig(seed=bundle.lineage.simulator_seed)
        )
        return OracleBaselinePolicyAdapter(oracle, policy_id=work.policy_id)
    if work.policy_role == "privileged_oracle":
        return _privileged_policy(work, bundle)
    if work.policy_role == "adversarial_shortcut":
        contract = _CONTRACT_BY_CATEGORY[work.category]
        return CandidateShortcutPolicy(
            policy_id=work.policy_id,
            action_id=contract.valid_action_set_a[0],
        )
    raise ValueError("Candidate policy role is not frozen.")


def _privileged_policy(
    work: CandidateValidationWorkItem,
    bundle: StressV3RuntimeBundle,
) -> OracleBaselinePolicyAdapter:
    payload = bundle.simulator_case.to_dict()
    snapshot = capture_observable_snapshot(
        payload["scenario_spec"],
        decision_index=0,
    )
    contract = _CONTRACT_BY_CATEGORY[work.category]
    future_action = contract.valid_action_set_a[0]
    if work.category != "timed_gap_overtake" or work.member != "B":
        valid = tuple(payload["stress_v3"]["valid_action_ids"])
        future_action = int(valid[0])
    event_plan = PrivilegedEventPlan(
        events=(
            PrivilegedEvent(
                event_id="privileged_followup",
                decision_index=2,
                action_id=future_action,
                semantic_label=_INTENT_BY_ACTION[future_action],
            ),
        )
    )
    reference = PrivilegedEventOracle(
        ObservableOracleConfig(seed=bundle.lineage.simulator_seed)
    ).decide(snapshot, event_plan)
    return OracleBaselinePolicyAdapter(reference, policy_id=work.policy_id)


__all__ = [
    "CandidateShortcutPolicy",
    "resolve_candidate_policy",
]

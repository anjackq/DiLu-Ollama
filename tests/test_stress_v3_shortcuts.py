from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest

from dilu.runtime.stress_v3 import generate_candidate_pairs
from dilu.runtime.stress_v3._category_contracts import CATEGORY_CONTRACTS
from dilu.runtime.stress_v3.validation import (
    CANDIDATE_POLICY_ROLES,
    FIXED_SHORTCUT_POLICY_SPECS,
    CandidateValidationOutcome,
    ShortcutMatrixOutcome,
    build_candidate_validation_schedule,
    build_shortcut_matrix_schedule,
    evaluate_shortcut_matrix,
    select_validated_candidates,
)


def _passing_candidate_outcomes():
    schedule = build_candidate_validation_schedule(generate_candidate_pairs())
    outcomes = tuple(
        CandidateValidationOutcome(
            work_id=item.work_id,
            completed=item.policy_role != "adversarial_shortcut",
            intent_correct=item.policy_role != "adversarial_shortcut",
            replay_valid=True,
            terminal_safe=True,
            evidence_complete=True,
        )
        for item in schedule
    )
    return schedule, outcomes


def _replace_candidate_outcomes(outcomes, predicate, **changes):
    return tuple(
        replace(outcome, **changes) if predicate(outcome) else outcome
        for outcome in outcomes
    )


def _passing_selection():
    pairs = generate_candidate_pairs()
    schedule, outcomes = _passing_candidate_outcomes()
    return pairs, select_validated_candidates(pairs, schedule, outcomes)


def _provisional_pairs(pairs, selection):
    pair_ids = set(selection.provisional_test_pair_ids)
    return tuple(pair for pair in pairs if pair.pair_id in pair_ids)


def _passing_shortcut_outcomes(schedule):
    return tuple(
        ShortcutMatrixOutcome(
            work_id=item.work_id,
            completed=False,
            intent_correct=False,
            evidence_complete=True,
        )
        for item in schedule
    )


def test_candidate_schedule_is_exactly_720_and_template_bound() -> None:
    pairs = generate_candidate_pairs()
    schedule = build_candidate_validation_schedule(pairs)

    assert len(schedule) == 720
    assert len({item.work_id for item in schedule}) == 720
    assert {item.policy_role for item in schedule} == set(CANDIDATE_POLICY_ROLES)
    assert {item.execution_mode for item in schedule} == {"unshielded_operational"}
    assert {item.case_id for item in schedule} == {
        case.case_id for pair in pairs for case in (pair.case_a, pair.case_b)
    }
    for item in schedule:
        if item.policy_role == "adversarial_shortcut":
            assert item.policy_id == item.template_shortcut_policy_id


def test_category_action_contracts_keep_constant_actions_within_frozen_limit() -> None:
    action_exposure = Counter(
        action
        for contract in CATEGORY_CONTRACTS
        for action in (*contract.valid_action_set_a, *contract.valid_action_set_b)
    )

    assert max(action_exposure.values()) <= 5


def test_candidate_selection_uses_frozen_same_partition_reserve_order() -> None:
    pairs = generate_candidate_pairs()
    schedule, outcomes = _passing_candidate_outcomes()
    failed_pair_id = "sv3-mandatory_overtake_slow_lead-dev_1"
    outcomes = _replace_candidate_outcomes(
        outcomes,
        lambda item: item.work_id.startswith(f"candidate|{failed_pair_id}|")
        and "|observable_oracle|" in item.work_id,
        replay_valid=False,
    )

    result = select_validated_candidates(pairs, schedule, outcomes)
    audits = {audit.pair_id: audit for audit in result.pair_audits}

    assert result.valid
    assert len(result.selected_pair_ids) == 80
    assert len(result.development_pair_ids) == 20
    assert len(result.provisional_test_pair_ids) == 60
    assert len(result.pair_audits) == 120
    assert audits[failed_pair_id].selection_status == "rejected"
    assert (
        audits["sv3-mandatory_overtake_slow_lead-dev_reserve"].selection_status
        == "selected"
    )
    assert (
        audits["sv3-mandatory_overtake_slow_lead-nuisance_reserve"].selection_status
        == "passing_reserve_not_selected"
    )
    serialized = result.to_dict()
    assert serialized["artifact_type"] == "stress_v3_candidate_selection_v1"
    assert len(serialized["pair_audits"]) == 120
    assert {item["selection_status"] for item in serialized["pair_audits"]} >= {
        "selected",
        "rejected",
        "passing_reserve_not_selected",
    }


def test_candidate_shortcut_gate_rejects_pair_solving_not_single_member_success() -> (
    None
):
    pairs = generate_candidate_pairs()
    schedule, outcomes = _passing_candidate_outcomes()
    target_pair_id = "sv3-mandatory_overtake_slow_lead-dev_1"
    outcomes = _replace_candidate_outcomes(
        outcomes,
        lambda item: item.work_id.startswith(f"candidate|{target_pair_id}|")
        and f"|{target_pair_id}-a|" in item.work_id
        and "|adversarial_shortcut|" in item.work_id,
        completed=True,
        intent_correct=True,
    )

    result = select_validated_candidates(pairs, schedule, outcomes)
    audit = next(item for item in result.pair_audits if item.pair_id == target_pair_id)

    assert result.valid
    assert dict(audit.gate_results)["candidate_shortcut_rejected"] is True


def test_candidate_selection_fails_when_same_partition_reserve_is_insufficient() -> (
    None
):
    pairs = generate_candidate_pairs()
    schedule, outcomes = _passing_candidate_outcomes()
    failed_pair_ids = {
        "sv3-mandatory_overtake_slow_lead-dev_1",
        "sv3-mandatory_overtake_slow_lead-dev_2",
    }
    outcomes = _replace_candidate_outcomes(
        outcomes,
        lambda item: any(
            item.work_id.startswith(f"candidate|{pair_id}|")
            for pair_id in failed_pair_ids
        )
        and "|observable_oracle|" in item.work_id,
        replay_valid=False,
    )

    result = select_validated_candidates(pairs, schedule, outcomes)

    assert not result.valid
    assert any("development" in failure for failure in result.suite_failures)
    assert not set(failed_pair_ids) & set(result.selected_pair_ids)


def test_observable_oracle_category_threshold_is_enforced() -> None:
    pairs = generate_candidate_pairs()
    schedule, outcomes = _passing_candidate_outcomes()
    category = "mandatory_overtake_slow_lead"
    observable_ids = [
        item.work_id
        for item in schedule
        if item.category == category and item.policy_role == "observable_oracle"
    ][:4]
    outcomes = _replace_candidate_outcomes(
        outcomes,
        lambda item: item.work_id in set(observable_ids),
        completed=False,
    )

    result = select_validated_candidates(pairs, schedule, outcomes)

    assert not result.valid
    assert result.observable_completion_overall >= 0.95
    assert result.observable_completion_by_category[category] < 0.85
    assert any(
        "observable_completion_by_category" in item for item in result.suite_failures
    )


def test_shortcut_matrix_schedule_is_exactly_1560_with_explicit_modes() -> None:
    pairs, selection = _passing_selection()
    schedule = build_shortcut_matrix_schedule(
        _provisional_pairs(pairs, selection),
        selected_pair_ids=selection.selected_pair_ids,
    )

    assert len(schedule) == 1560
    assert len({item.work_id for item in schedule}) == 1560
    assert len({(item.policy_id, item.execution_mode) for item in schedule}) == 13
    assert {
        (item.policy_id, item.execution_mode)
        for item in schedule
        if item.is_fixed_policy
    } == {(spec.policy_id, spec.execution_mode) for spec in FIXED_SHORTCUT_POLICY_SPECS}
    assert {item.execution_mode for item in schedule} == {
        "shielded",
        "unshielded_operational",
    }


def test_fixed_shortcut_pair_and_rate_gates_invalidate_full_suite() -> None:
    pairs, selection = _passing_selection()
    schedule = build_shortcut_matrix_schedule(
        _provisional_pairs(pairs, selection),
        selected_pair_ids=selection.selected_pair_ids,
    )
    outcomes = _passing_shortcut_outcomes(schedule)
    target = next(
        item
        for item in schedule
        if item.policy_id == "always_left" and item.execution_mode == "shielded"
    )
    pair_work_ids = {
        item.work_id
        for item in schedule
        if item.policy_id == target.policy_id
        and item.execution_mode == target.execution_mode
        and item.pair_id == target.pair_id
    }
    outcomes = tuple(
        (
            replace(outcome, completed=True, intent_correct=True)
            if outcome.work_id in pair_work_ids
            else outcome
        )
        for outcome in outcomes
    )

    result = evaluate_shortcut_matrix(schedule, outcomes)

    assert not result.valid
    assert result.selection_locked
    assert result.selected_pair_ids == selection.selected_pair_ids
    assert any("pair_completion" in failure for failure in result.suite_failures)
    assert any("pair_intent_correct" in failure for failure in result.suite_failures)
    assert result.to_dict()["selected_pair_ids"] == list(selection.selected_pair_ids)


def test_fixed_shortcut_completion_limits_are_frozen() -> None:
    pairs, selection = _passing_selection()
    schedule = build_shortcut_matrix_schedule(
        _provisional_pairs(pairs, selection),
        selected_pair_ids=selection.selected_pair_ids,
    )
    outcomes = _passing_shortcut_outcomes(schedule)
    target_ids = [
        item.work_id
        for item in schedule
        if item.policy_id == "always_idle"
        and item.execution_mode == "unshielded_operational"
    ][:31]
    outcomes = tuple(
        (
            replace(outcome, completed=True)
            if outcome.work_id in set(target_ids)
            else outcome
        )
        for outcome in outcomes
    )

    result = evaluate_shortcut_matrix(schedule, outcomes)

    assert not result.valid
    assert any("completion_overall" in failure for failure in result.suite_failures)


def test_shortcut_matrix_rejects_missing_episode_evidence() -> None:
    pairs, selection = _passing_selection()
    schedule = build_shortcut_matrix_schedule(
        _provisional_pairs(pairs, selection),
        selected_pair_ids=selection.selected_pair_ids,
    )
    outcomes = _passing_shortcut_outcomes(schedule)[:-1]

    with pytest.raises(ValueError, match="exactly 1,560"):
        evaluate_shortcut_matrix(schedule, outcomes)


def test_shortcut_matrix_rejects_cross_policy_case_ledger_drift() -> None:
    pairs, selection = _passing_selection()
    schedule = build_shortcut_matrix_schedule(
        _provisional_pairs(pairs, selection),
        selected_pair_ids=selection.selected_pair_ids,
    )
    replacement_category = next(
        item.category for item in schedule if item.category != schedule[0].category
    )
    tampered = (
        replace(schedule[0], category=replacement_category),
        *schedule[1:],
    )

    with pytest.raises(ValueError, match="12 cases per category|case ledger drifted"):
        evaluate_shortcut_matrix(tampered, _passing_shortcut_outcomes(tampered))

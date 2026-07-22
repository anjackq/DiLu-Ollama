from __future__ import annotations

from collections import Counter, defaultdict

from ._category_contracts import CATEGORY_CONTRACTS
from ._validation_models import (
    SHORTCUT_POLICY_SPECS,
    ShortcutMatrixOutcome,
    ShortcutMatrixResult,
    ShortcutMatrixWorkItem,
    ShortcutPolicyAudit,
    ShortcutPolicySpec,
)
from .schema import CounterfactualCase, CounterfactualPair


def build_shortcut_matrix_schedule(
    provisional_pairs: tuple[CounterfactualPair, ...],
    *,
    selected_pair_ids: tuple[str, ...],
) -> tuple[ShortcutMatrixWorkItem, ...]:
    _validate_provisional_pairs(provisional_pairs, selected_pair_ids)
    items = tuple(
        _shortcut_work_item(pair, case, spec, selected_pair_ids)
        for spec in SHORTCUT_POLICY_SPECS
        for pair in provisional_pairs
        for case in (pair.case_a, pair.case_b)
    )
    if len(items) != 1560 or len({item.work_id for item in items}) != 1560:
        raise ValueError("Shortcut matrix requires exactly 1,560 unique episodes.")
    return items


def evaluate_shortcut_matrix(
    schedule: tuple[ShortcutMatrixWorkItem, ...],
    outcomes: tuple[ShortcutMatrixOutcome, ...],
) -> ShortcutMatrixResult:
    _validate_shortcut_schedule(schedule)
    outcome_by_id = _index_shortcut_outcomes(schedule, outcomes)
    policy_audits = tuple(
        _audit_policy(spec, schedule, outcome_by_id) for spec in SHORTCUT_POLICY_SPECS
    )
    suite_failures = tuple(
        failure for audit in policy_audits for failure in audit.failures
    )
    return ShortcutMatrixResult(
        valid=not suite_failures,
        selection_locked=True,
        selected_pair_ids=schedule[0].selected_pair_ids,
        policy_audits=policy_audits,
        suite_failures=suite_failures,
    )


def _shortcut_work_item(
    pair: CounterfactualPair,
    case: CounterfactualCase,
    spec: ShortcutPolicySpec,
    selected_pair_ids: tuple[str, ...],
) -> ShortcutMatrixWorkItem:
    return ShortcutMatrixWorkItem(
        work_id=(
            f"shortcut|{spec.policy_id}|{spec.execution_mode}|"
            f"{pair.pair_id}|{case.case_id}"
        ),
        pair_id=pair.pair_id,
        case_id=case.case_id,
        member=case.member,
        category=pair.category,
        policy_id=spec.policy_id,
        execution_mode=spec.execution_mode,
        is_fixed_policy=spec.is_fixed_policy,
        selected_pair_ids=selected_pair_ids,
    )


def _audit_policy(
    spec: ShortcutPolicySpec,
    schedule: tuple[ShortcutMatrixWorkItem, ...],
    outcomes: dict[str, ShortcutMatrixOutcome],
) -> ShortcutPolicyAudit:
    items = tuple(
        item
        for item in schedule
        if item.policy_id == spec.policy_id
        and item.execution_mode == spec.execution_mode
    )
    policy_outcomes = tuple(outcomes[item.work_id] for item in items)
    completed = Counter()
    totals = Counter()
    by_pair: dict[str, list[ShortcutMatrixOutcome]] = defaultdict(list)
    for item in items:
        outcome = outcomes[item.work_id]
        totals[item.category] += 1
        completed[item.category] += int(outcome.completed)
        by_pair[item.pair_id].append(outcome)
    completion_by_category = {
        contract.category: completed[contract.category] / totals[contract.category]
        for contract in CATEGORY_CONTRACTS
    }
    completion_overall = sum(completed.values()) / sum(totals.values())
    pair_completion_violations = tuple(
        pair_id
        for pair_id, pair_outcomes in by_pair.items()
        if len(pair_outcomes) != 2 or all(item.completed for item in pair_outcomes)
    )
    pair_intent_violations = tuple(
        pair_id
        for pair_id, pair_outcomes in by_pair.items()
        if len(pair_outcomes) != 2 or all(item.intent_correct for item in pair_outcomes)
    )
    failures: list[str] = []
    identity = f"{spec.policy_id}:{spec.execution_mode}"
    if any(
        not item.evidence_complete or item.error is not None for item in policy_outcomes
    ):
        failures.append(f"evidence_complete:{identity}")
    if spec.is_fixed_policy:
        failures.extend(
            f"pair_completion:{identity}:{pair_id}"
            for pair_id in pair_completion_violations
        )
        failures.extend(
            f"pair_intent_correct:{identity}:{pair_id}"
            for pair_id in pair_intent_violations
        )
        if completion_overall > 0.25:
            failures.append(
                f"completion_overall:{identity}:{completion_overall:.6f}>0.250000"
            )
        for contract in CATEGORY_CONTRACTS:
            rate = completion_by_category[contract.category]
            if rate > 0.50:
                failures.append(
                    "completion_by_category:"
                    f"{identity}:{contract.category}:{rate:.6f}>0.500000"
                )
    return ShortcutPolicyAudit(
        policy_id=spec.policy_id,
        execution_mode=spec.execution_mode,
        is_fixed_policy=spec.is_fixed_policy,
        completion_overall=completion_overall,
        completion_by_category=completion_by_category,
        pair_completion_violations=pair_completion_violations,
        pair_intent_correct_violations=pair_intent_violations,
        failures=tuple(failures),
    )


def _index_shortcut_outcomes(
    schedule: tuple[ShortcutMatrixWorkItem, ...],
    outcomes: tuple[ShortcutMatrixOutcome, ...],
) -> dict[str, ShortcutMatrixOutcome]:
    if not isinstance(outcomes, tuple) or len(outcomes) != 1560:
        raise ValueError("Shortcut matrix requires exactly 1,560 outcomes.")
    outcome_ids = [item.work_id for item in outcomes]
    if len(outcome_ids) != len(set(outcome_ids)):
        raise ValueError("Shortcut outcomes contain duplicate work IDs.")
    if set(outcome_ids) != {item.work_id for item in schedule}:
        raise ValueError("Shortcut outcomes do not cover the frozen matrix.")
    return {item.work_id: item for item in outcomes}


def _validate_provisional_pairs(
    pairs: tuple[CounterfactualPair, ...],
    selected_pair_ids: tuple[str, ...],
) -> None:
    if not isinstance(pairs, tuple) or len(pairs) != 60:
        raise ValueError("Shortcut matrix requires exactly 60 provisional pairs.")
    if not isinstance(selected_pair_ids, tuple) or len(selected_pair_ids) != 80:
        raise ValueError("Shortcut matrix requires the frozen 80-pair selection.")
    if len(set(selected_pair_ids)) != 80:
        raise ValueError("Selected pair IDs must be unique.")
    provisional_ids = {pair.pair_id for pair in pairs}
    if len(provisional_ids) != 60 or not provisional_ids.issubset(selected_pair_ids):
        raise ValueError("Provisional pairs drifted from the frozen selection.")
    counts = Counter(pair.category for pair in pairs)
    expected_categories = {contract.category for contract in CATEGORY_CONTRACTS}
    if set(counts) != expected_categories or set(counts.values()) != {6}:
        raise ValueError("Shortcut matrix requires six provisional pairs per category.")
    for pair in pairs:
        if not isinstance(pair, CounterfactualPair):
            raise ValueError("Shortcut matrix received an invalid pair.")
        if pair.case_a.scenario_parameters["coverage_partition"] == "development":
            raise ValueError(
                "Development pairs cannot enter the sealed shortcut matrix."
            )


def _validate_shortcut_schedule(
    schedule: tuple[ShortcutMatrixWorkItem, ...],
) -> None:
    if not isinstance(schedule, tuple) or len(schedule) != 1560:
        raise ValueError("Shortcut matrix requires exactly 1,560 scheduled episodes.")
    if len({item.work_id for item in schedule}) != 1560:
        raise ValueError("Shortcut matrix work IDs must be unique.")
    selection_snapshots = {item.selected_pair_ids for item in schedule}
    if len(selection_snapshots) != 1:
        raise ValueError("Shortcut matrix selection changed after validation.")
    selected_pair_ids = next(iter(selection_snapshots))
    if len(selected_pair_ids) != 80 or len(set(selected_pair_ids)) != 80:
        raise ValueError("Shortcut matrix lost the frozen 80-pair selection.")
    observed_specs = {
        (item.policy_id, item.execution_mode, item.is_fixed_policy) for item in schedule
    }
    expected_specs = {
        (spec.policy_id, spec.execution_mode, spec.is_fixed_policy)
        for spec in SHORTCUT_POLICY_SPECS
    }
    if observed_specs != expected_specs:
        raise ValueError("Shortcut policy matrix drifted from the frozen plan.")
    expected_cases: set[tuple[str, str, str, str]] | None = None
    for spec in SHORTCUT_POLICY_SPECS:
        items = tuple(
            item
            for item in schedule
            if item.policy_id == spec.policy_id
            and item.execution_mode == spec.execution_mode
        )
        if len(items) != 120:
            raise ValueError("Each shortcut policy requires exactly 120 cases.")
        identities = {
            (item.pair_id, item.case_id, item.member, item.category) for item in items
        }
        if len(identities) != 120:
            raise ValueError("Shortcut policy case identities must be unique.")
        if expected_cases is None:
            expected_cases = identities
        elif identities != expected_cases:
            raise ValueError("Shortcut policy case ledger drifted across policies.")
        if not {item.pair_id for item in items}.issubset(selected_pair_ids):
            raise ValueError("Shortcut policy includes a post-selection pair.")
        pair_members: dict[str, set[str]] = defaultdict(set)
        category_counts: Counter[str] = Counter()
        for item in items:
            pair_members[item.pair_id].add(item.member)
            category_counts[item.category] += 1
        if len(pair_members) != 60 or any(
            members != {"A", "B"} for members in pair_members.values()
        ):
            raise ValueError("Shortcut policy requires 60 complete A/B pairs.")
        if set(category_counts) != {
            contract.category for contract in CATEGORY_CONTRACTS
        } or set(category_counts.values()) != {12}:
            raise ValueError("Shortcut policy requires 12 cases per category.")


__all__ = [
    "build_shortcut_matrix_schedule",
    "evaluate_shortcut_matrix",
]

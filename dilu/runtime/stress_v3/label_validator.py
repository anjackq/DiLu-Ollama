from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .schema import IntentLabel


@dataclass(frozen=True)
class SnapshotLabelValidationResult:
    valid: bool
    reason_codes: tuple[str, ...]
    observed_difference_paths: tuple[str, ...]
    intent_a_correct: bool
    intent_b_correct: bool
    intent_pair_correct: int


def validate_snapshot_label_pair(
    *,
    pair_id: str,
    intervention_path: str,
    snapshot_a: Mapping[str, object],
    snapshot_b: Mapping[str, object],
    valid_semantic_labels_a: tuple[IntentLabel, ...],
    valid_semantic_labels_b: tuple[IntentLabel, ...],
    oracle_label_a: IntentLabel,
    oracle_label_b: IntentLabel,
) -> SnapshotLabelValidationResult:
    _require_text("pair_id", pair_id)
    _require_text("intervention_path", intervention_path)
    reasons: list[str] = []
    labels_a = _validate_label_set("valid_semantic_labels_a", valid_semantic_labels_a)
    labels_b = _validate_label_set("valid_semantic_labels_b", valid_semantic_labels_b)
    if set(labels_a) & set(labels_b):
        reasons.append("semantic_sets_overlap")

    canonical_a = _canonical_snapshot(snapshot_a)
    canonical_b = _canonical_snapshot(snapshot_b)
    differences: list[str] = []
    _collect_difference_paths(canonical_a, canonical_b, (), differences)
    observed_paths = tuple(differences)
    if intervention_path not in observed_paths:
        reasons.append("named_intervention_missing")
    if observed_paths != (intervention_path,):
        reasons.append("undeclared_snapshot_difference")

    intent_a_correct = oracle_label_a in labels_a
    intent_b_correct = oracle_label_b in labels_b
    if not intent_a_correct:
        reasons.append("oracle_label_a_invalid")
    if not intent_b_correct:
        reasons.append("oracle_label_b_invalid")
    valid = not reasons
    return SnapshotLabelValidationResult(
        valid=valid,
        reason_codes=tuple(reasons),
        observed_difference_paths=observed_paths,
        intent_a_correct=intent_a_correct,
        intent_b_correct=intent_b_correct,
        intent_pair_correct=int(valid and intent_a_correct and intent_b_correct),
    )


def _canonical_snapshot(snapshot: Mapping[str, object]) -> dict[str, object]:
    if not isinstance(snapshot, Mapping):
        raise ValueError("Snapshot label validation requires mappings.")
    expected = {"snapshot_schema", "decision_index", "ego", "vehicles"}
    if set(snapshot) != expected:
        raise ValueError("Snapshot label validation received non-observable fields.")
    if snapshot["snapshot_schema"] != "stress_v3_observable_snapshot_v1":
        raise ValueError("Snapshot label validation received an unknown schema.")
    ego = _canonical_value(snapshot["ego"])
    vehicles_raw = snapshot["vehicles"]
    if not isinstance(vehicles_raw, Sequence) or isinstance(vehicles_raw, str):
        raise ValueError("Snapshot vehicles must be a sequence.")
    vehicles: dict[str, object] = {}
    for item in vehicles_raw:
        if not isinstance(item, Mapping):
            raise ValueError("Snapshot vehicle must be a mapping.")
        vehicle = {str(key): _canonical_value(value) for key, value in item.items()}
        track_id = vehicle.pop("track_id", None)
        _require_text("track_id", track_id)
        if track_id in vehicles:
            raise ValueError("Snapshot track IDs must be unique.")
        vehicles[track_id] = dict(sorted(vehicle.items()))
    return {
        "decision_index": snapshot["decision_index"],
        "ego": ego,
        "vehicles": dict(sorted(vehicles.items())),
    }


def _canonical_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return tuple(_canonical_value(item) for item in value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError("Snapshot contains a non-canonical value.")


def _collect_difference_paths(
    left: object,
    right: object,
    path: tuple[str, ...],
    output: list[str],
) -> None:
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            child = (*path, key)
            if key not in left or key not in right:
                output.append(".".join(child))
            else:
                _collect_difference_paths(left[key], right[key], child, output)
        return
    if left != right:
        output.append(".".join(path))


def _validate_label_set(
    name: str,
    values: object,
) -> tuple[IntentLabel, ...]:
    if not isinstance(values, tuple) or not values or len(values) != len(set(values)):
        raise ValueError(f"{name} must be a non-empty unique tuple.")
    if not all(isinstance(item, IntentLabel) for item in values):
        raise ValueError(f"{name} must contain IntentLabel values.")
    if {IntentLabel.AMBIGUOUS, IntentLabel.NONE} & set(values):
        raise ValueError(f"{name} cannot contain ambiguous labels.")
    return values


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


__all__ = ["SnapshotLabelValidationResult", "validate_snapshot_label_pair"]

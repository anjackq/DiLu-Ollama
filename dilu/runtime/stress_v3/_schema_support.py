from __future__ import annotations

import math
from enum import Enum
import re
from types import MappingProxyType
from typing import AbstractSet, Mapping


_SHA256_PATTERN = re.compile(r"\Asha256:[0-9a-f]{64}\Z")
PAIR_FIELDS = frozenset(
    {
        "artifact_type",
        "schema_version",
        "pair_id",
        "template_id",
        "category",
        "intervention_field",
        "value_a",
        "value_b",
        "nuisance_state_hash",
        "shared_prefix_hash",
        "decision_snapshot_key",
        "eligible_decision_window",
        "valid_action_set_a",
        "valid_action_set_b",
        "valid_semantic_set_a",
        "valid_semantic_set_b",
        "required_events_a",
        "required_events_b",
        "endpoint_predicate_a",
        "endpoint_predicate_b",
        "case_a",
        "case_b",
        "pair_fingerprint",
    }
)
CASE_FIELDS = frozenset(
    {
        "case_id",
        "pair_id",
        "member",
        "template_id",
        "category",
        "intervention_field",
        "intervention_value",
        "snapshot_key",
        "scenario_parameters",
        "valid_action_ids",
        "valid_semantic_labels",
        "required_event_ids",
        "endpoint_predicate",
    }
)


def freeze_scalar_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{name} must be a non-empty JSON mapping.")
    frozen: dict[str, object] = {}
    for key in sorted(value):
        require_text(f"{name} key", key)
        require_json_scalar(f"{name}.{key}", value[key])
        frozen[key] = value[key]
    return MappingProxyType(frozen)


def thaw_mapping(value: Mapping[str, object]) -> dict[str, object]:
    return {key: value[key] for key in sorted(value)}


def mapping_differences(
    left: Mapping[str, object],
    right: Mapping[str, object],
) -> set[str]:
    keys = set(left) | set(right)
    return {key for key in keys if left.get(key) != right.get(key)}


def validate_actions(values: object) -> None:
    if not isinstance(values, tuple) or not values or len(values) != len(set(values)):
        raise ValueError("valid_action_ids must be a non-empty unique tuple.")
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in range(5)
        ):
            raise ValueError("valid_action_ids must use canonical action IDs 0-4.")


def validate_enum_tuple(
    name: str,
    values: object,
    *,
    enum_type: type[Enum],
    forbidden: frozenset[Enum] = frozenset(),
) -> None:
    if not isinstance(values, tuple) or not values or len(values) != len(set(values)):
        raise ValueError(f"{name} must be a non-empty unique tuple.")
    if not all(isinstance(value, enum_type) for value in values):
        raise ValueError(f"{name} contains a value outside {enum_type.__name__}.")
    if forbidden & set(values):
        raise ValueError(f"{name} contains a forbidden value.")


def validate_text_tuple(name: str, values: object) -> None:
    if not isinstance(values, tuple) or not values or len(values) != len(set(values)):
        raise ValueError(f"{name} must be a non-empty unique tuple.")
    for value in values:
        require_text(name, value)


def require_exact_fields(value: object, fields: AbstractSet[str], name: str) -> None:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{name} fields drifted.")


def require_json_scalar(name: str, value: object) -> None:
    valid = value is None or isinstance(value, (str, bool, int, float))
    if not valid or isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite JSON scalar.")


def require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


def require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")


def require_sha256(name: str, value: object) -> None:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be a full sha256 digest.")


__all__ = [
    "CASE_FIELDS",
    "PAIR_FIELDS",
    "freeze_scalar_mapping",
    "mapping_differences",
    "require_exact_fields",
    "require_json_scalar",
    "require_nonnegative_int",
    "require_sha256",
    "require_text",
    "thaw_mapping",
    "validate_actions",
    "validate_enum_tuple",
    "validate_text_tuple",
]

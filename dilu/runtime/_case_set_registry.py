"""Registered benchmark case sets that factorial campaigns may bind to."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ._minimal_factorial_schedule_support import canonical_sha256
from .task_benchmark import build_benchmark_case_set_fingerprint

STRESS_V2_CASE_FINGERPRINT = (
    "sha256:bd6d65d694a1452e0770e9854e478bb463be8302168e8c17396e86786401fd33"
)
REACTIVE_V1_CASE_FINGERPRINT = (
    "sha256:6504adc7ab7bf5f8b085d8ef302c7303ace48065f8d025ec251d4a1a9b7f12fb"
)


@dataclass(frozen=True)
class CaseSetSpec:
    name: str
    short_fingerprint: str
    case_count: int
    categories: int
    cases_per_category: int
    predicate_fingerprint: str


REGISTERED_CASE_SETS: Mapping[str, CaseSetSpec] = MappingProxyType(
    {
        STRESS_V2_CASE_FINGERPRINT: CaseSetSpec(
            "dilu_highway_reactive_stress_v2",
            "dilu_highway_reactive_stress_v2:ed2f63e396fc1b87",
            120,
            10,
            12,
            "9cada55048a6f6bc40ea52de0a4719ae189fe979aa244f7eb5a01b2f657739ed",
        ),
        REACTIVE_V1_CASE_FINGERPRINT: CaseSetSpec(
            "dilu_highway_reactive_v1",
            "dilu_highway_reactive_v1:c4ef010a1b3c946f",
            60,
            6,
            10,
            "32c654168ef7888da47b57bddc3b26e0b6cdc40ddd29b0b5798850ea10634fca",
        ),
    }
)


def registered_case_fingerprint(case_set: Mapping[str, Any]) -> str:
    """Validate a raw case set against its registration and return its full fingerprint."""
    cases = case_set.get("cases") if isinstance(case_set, Mapping) else None
    if not isinstance(cases, list):
        raise ValueError("Case-set count drifted.")
    name = str(case_set.get("benchmark_name") or "")
    matches = [
        (fingerprint, spec)
        for fingerprint, spec in REGISTERED_CASE_SETS.items()
        if spec.name == name
    ]
    if not matches:
        raise ValueError(f"Case set is not registered: {name or '<unnamed>'}.")
    fingerprint, spec = matches[0]
    if len(cases) != spec.case_count:
        raise ValueError("Case-set count drifted.")
    categories = {case.get("category") for case in cases}
    if len(categories) != spec.categories or any(
        sum(case.get("category") == category for case in cases) != spec.cases_per_category
        for category in categories
    ):
        raise ValueError("Case categories drifted.")
    if build_benchmark_case_set_fingerprint(dict(case_set)) != spec.short_fingerprint:
        raise ValueError("Short case fingerprint drifted.")
    if "sha256:" + canonical_sha256(case_set) != fingerprint:
        raise ValueError("Full case fingerprint drifted.")
    return fingerprint


__all__ = [
    "REACTIVE_V1_CASE_FINGERPRINT",
    "REGISTERED_CASE_SETS",
    "STRESS_V2_CASE_FINGERPRINT",
    "CaseSetSpec",
    "registered_case_fingerprint",
]

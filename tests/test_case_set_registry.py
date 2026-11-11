"""Registered case sets for factorial campaigns (Stress V2 + standard reactive V1)."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from dilu.runtime._minimal_factorial_manifest import (
    CASE_FINGERPRINT,
    REGISTERED_CASE_SETS,
    case_fingerprint,
)
from dilu.runtime.minimal_factorial_schedule import select_stage1_cases

_ROOT = Path(__file__).resolve().parents[1]
_REACTIVE_V1 = (
    "sha256:6504adc7ab7bf5f8b085d8ef302c7303ace48065f8d025ec251d4a1a9b7f12fb"
)


def _load(name: str) -> dict:
    path = _ROOT / "benchmarks" / name / "cases.json"
    return json.loads(path.read_text(encoding="utf-8"))


class CaseSetRegistryTest(unittest.TestCase):
    def test_stress_v2_fingerprint_is_unchanged(self) -> None:
        self.assertEqual(case_fingerprint(_load("dilu_highway_reactive_stress_v2")), CASE_FINGERPRINT)

    def test_standard_reactive_v1_is_registered(self) -> None:
        self.assertEqual(case_fingerprint(_load("dilu_highway_reactive_v1")), _REACTIVE_V1)
        spec = REGISTERED_CASE_SETS[_REACTIVE_V1]
        self.assertEqual((spec.case_count, spec.categories, spec.cases_per_category), (60, 6, 10))

    def test_each_registered_suite_pins_its_task_predicates(self) -> None:
        from dilu.runtime._minimal_factorial_schedule_support import canonical_sha256

        for name in ("dilu_highway_reactive_stress_v2", "dilu_highway_reactive_v1"):
            case_set = _load(name)
            spec = REGISTERED_CASE_SETS[case_fingerprint(case_set)]
            observed = canonical_sha256([case["success_criteria"] for case in case_set["cases"]])
            self.assertEqual(spec.predicate_fingerprint, observed, name)

    def test_rejects_count_drift_with_the_existing_message(self) -> None:
        case_set = _load("dilu_highway_reactive_stress_v2")
        case_set["cases"] = case_set["cases"][:-1]
        with self.assertRaisesRegex(ValueError, "Case-set count drifted"):
            case_fingerprint(case_set)

    def test_rejects_content_drift_of_a_registered_suite(self) -> None:
        case_set = copy.deepcopy(_load("dilu_highway_reactive_v1"))
        case_set["cases"][0]["seed"] = int(case_set["cases"][0]["seed"]) + 1
        with self.assertRaisesRegex(ValueError, "fingerprint drifted"):
            case_fingerprint(case_set)

    def test_rejects_unregistered_suite(self) -> None:
        with self.assertRaisesRegex(ValueError, "not registered"):
            case_fingerprint(_load("dilu_highway_reactive_stress_v1"))


class StageOneSelectionTest(unittest.TestCase):
    def test_default_selection_keeps_three_cases_per_category(self) -> None:
        selected = select_stage1_cases(
            _load("dilu_highway_reactive_stress_v2"), "iclr2027-minimal-factorial-v1"
        )
        self.assertEqual(len(selected), 30)

    def test_per_category_selects_all_standard_cases(self) -> None:
        case_set = _load("dilu_highway_reactive_v1")
        selected = select_stage1_cases(case_set, "iclr2027-standard-suite-v9", per_category=10)
        self.assertEqual(
            sorted(case["case_id"] for case in selected),
            sorted(case["case_id"] for case in case_set["cases"]),
        )

    def test_per_category_cannot_exceed_registered_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "per_category"):
            select_stage1_cases(_load("dilu_highway_reactive_v1"), "x", per_category=11)


if __name__ == "__main__":
    unittest.main()

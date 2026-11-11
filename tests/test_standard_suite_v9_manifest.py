"""Registered V9 standard-suite manifest: 5 models x 60 cases x {c010, c111}."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from dilu.runtime._minimal_factorial_manifest import (
    build_harness_config,
    load_experiment_manifest,
)
from dilu.runtime.minimal_factorial_schedule import (
    _condition_indexes,
    _include_stage2,
    select_stage1_cases,
)

_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST = _ROOT / "configs" / "iclr2027" / "standard_suite_factorial_v9.yaml"


class StandardSuiteV9ManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = load_experiment_manifest(_MANIFEST)

    def test_binds_the_standard_reactive_suite_and_five_models(self) -> None:
        self.assertEqual(self.manifest.case_path, "benchmarks/dilu_highway_reactive_v1/cases.json")
        self.assertEqual(
            [model.tag for model in self.manifest.models],
            ["qwen3:0.6b", "llama3.2:1b", "llama3.2:3b", "gemma3:4b", "qwen3:8b"],
        )

    def test_conditions_are_c010_and_c111_without_stage2(self) -> None:
        condition_ids = [
            build_harness_config(self.manifest, index).condition_id()
            for index in _condition_indexes(self.manifest)
        ]
        self.assertEqual(condition_ids, ["c010", "c111"])
        self.assertFalse(_include_stage2(self.manifest))

    def test_stage1_selects_all_sixty_cases(self) -> None:
        case_set = json.loads((_ROOT / self.manifest.case_path).read_text(encoding="utf-8"))
        selected = select_stage1_cases(
            case_set,
            self.manifest.selection.stage1_hash_prefix,
            per_category=int(self.manifest.selection.stage1_cases_per_category),
        )
        self.assertEqual(len(selected), 60)


if __name__ == "__main__":
    unittest.main()

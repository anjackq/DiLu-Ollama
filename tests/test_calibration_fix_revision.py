"""Fix-revision gate for matched non-LLM calibration (real git repositories)."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

from dilu.runtime._calibration_fix_revision import (
    FixRevisionRegistration,
    evaluator_import_closure,
    load_fix_revision_registration,
    require_fix_revision_checkout,
)
from dilu.runtime._minimal_factorial_schedule_support import canonical_sha256

_CASES = ({"case_id": "a", "success_criteria": {"hold_steps": 2}},)
_SCORING = "dilu/runtime/dilu_scoring.py"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class FixRevisionGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name)
        _git(self.repo, "init", "-q")
        _write(self.repo, _SCORING, "SCORE = 1\n")
        _write(self.repo, "dilu/runtime/evaluator.py", "X = 1\n")
        _write(self.repo, "dilu/runtime/transport.py", "T = 1\n")
        self.frozen = _commit(self.repo, "frozen")
        scoring = (self.repo / _SCORING).read_bytes()
        self.snapshot = {
            "code_revision": self.frozen,
            "scoring_fingerprint": hashlib.sha256(scoring).hexdigest(),
            "predicate_fingerprint": canonical_sha256(
                [case["success_criteria"] for case in _CASES]
            ),
        }
        self.surface = (_SCORING, "dilu/runtime/evaluator.py", "dilu/runtime/transport.py")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _registration(self, allowlist: dict[str, str]) -> FixRevisionRegistration:
        return FixRevisionRegistration(frozen_revision=self.frozen, allowlist=allowlist)

    def _gate(self, allowlist: dict[str, str]) -> dict:
        return require_fix_revision_checkout(
            self.repo, self.snapshot, _CASES, self._registration(allowlist), self.surface
        )

    def test_accepts_descendant_whose_surface_changes_are_allowlisted(self) -> None:
        _write(self.repo, "dilu/runtime/transport.py", "T = 2\n")
        head = _commit(self.repo, "fix")
        record = self._gate({"dilu/runtime/transport.py": "LLM-only transport"})
        self.assertEqual(record["execution_revision"], head)
        self.assertEqual(record["frozen_revision"], self.frozen)
        self.assertEqual(record["allowlisted_changes"], ["dilu/runtime/transport.py"])

    def test_accepts_frozen_revision_itself_with_empty_allowlist(self) -> None:
        record = self._gate({})
        self.assertEqual(record["execution_revision"], self.frozen)
        self.assertEqual(record["allowlisted_changes"], [])

    def test_rejects_unallowlisted_surface_change(self) -> None:
        _write(self.repo, "dilu/runtime/evaluator.py", "X = 2\n")
        _commit(self.repo, "drift")
        with self.assertRaisesRegex(ValueError, "dilu/runtime/evaluator.py"):
            self._gate({})

    def test_ignores_changes_outside_the_evaluation_surface(self) -> None:
        _write(self.repo, "docs/notes.md", "n\n")
        _commit(self.repo, "docs")
        self.assertEqual(self._gate({})["allowlisted_changes"], [])

    def test_rejects_stale_allowlist_entry(self) -> None:
        with self.assertRaisesRegex(ValueError, "stale"):
            self._gate({"dilu/runtime/transport.py": "unused"})

    def test_rejects_scoring_drift_even_if_allowlisted(self) -> None:
        _write(self.repo, _SCORING, "SCORE = 2\n")
        _commit(self.repo, "scoring")
        with self.assertRaisesRegex(ValueError, "scoring"):
            self._gate({_SCORING: "should never be allowed"})

    def test_rejects_non_descendant_checkout(self) -> None:
        _git(self.repo, "checkout", "-q", "--orphan", "other")
        _commit(self.repo, "unrelated")
        with self.assertRaisesRegex(ValueError, "descend"):
            self._gate({})

    def test_rejects_dirty_checkout(self) -> None:
        _write(self.repo, "untracked.py", "u\n")
        with self.assertRaisesRegex(ValueError, "clean"):
            self._gate({})

    def test_rejects_registration_for_another_frozen_revision(self) -> None:
        registration = FixRevisionRegistration(frozen_revision="b" * 40, allowlist={})
        with self.assertRaisesRegex(ValueError, "frozen revision"):
            require_fix_revision_checkout(
                self.repo, self.snapshot, _CASES, registration, self.surface
            )

    def test_rejects_predicate_drift(self) -> None:
        drifted = ({"case_id": "a", "success_criteria": {"hold_steps": 3}},)
        with self.assertRaisesRegex(ValueError, "predicate"):
            require_fix_revision_checkout(
                self.repo, self.snapshot, drifted, self._registration({}), self.surface
            )


class RegistrationLoadingTest(unittest.TestCase):
    def test_loads_yaml_registration_and_requires_rationales(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.yaml"
            good.write_text(
                "frozen_revision: " + "a" * 40 + "\n"
                "allowlist:\n  dilu/x.py: additive V8 enum\n",
                encoding="utf-8",
            )
            registration = load_fix_revision_registration(good)
            self.assertEqual(registration.frozen_revision, "a" * 40)
            self.assertEqual(dict(registration.allowlist), {"dilu/x.py": "additive V8 enum"})

            bad = Path(tmp) / "bad.yaml"
            bad.write_text(
                "frozen_revision: " + "a" * 40 + "\nallowlist:\n  dilu/x.py: ''\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "rationale"):
                load_fix_revision_registration(bad)


class EvaluatorClosureTest(unittest.TestCase):
    def test_closure_covers_scoring_and_baseline_evaluator(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        closure = evaluator_import_closure(repo_root)
        self.assertIn("dilu/runtime/dilu_scoring.py", closure)
        self.assertIn("evaluate_non_llm_baselines.py", closure)
        self.assertIn("dilu/runtime/non_llm_baselines.py", closure)
        self.assertTrue(all("\\" not in path for path in closure))


if __name__ == "__main__":
    unittest.main()

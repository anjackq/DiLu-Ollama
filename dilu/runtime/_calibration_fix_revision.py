"""Registered fix-revision gate for matched non-LLM calibration.

The frozen-checkout gate requires HEAD to equal the claim revision. When the
registered calibration path itself needs a later bug fix, this gate accepts a
descendant revision instead, provided that (i) the checkout is clean, (ii) every
file of the evaluator's import closure that differs from the frozen revision is
named in a registered allowlist with a rationale, (iii) the allowlist has no
stale entries, and (iv) the scoring implementation and task predicates are
byte-identical to the claim fingerprints.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from ._minimal_factorial_schedule_support import canonical_sha256

_REVISION_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_SCORING_PATH = "dilu/runtime/dilu_scoring.py"
_CLOSURE_ROOT_MODULES = (
    "evaluate_non_llm_baselines",
    "dilu.runtime.minimal_factorial_calibration",
)


@dataclass(frozen=True)
class FixRevisionRegistration:
    frozen_revision: str
    allowlist: Mapping[str, str]


def load_fix_revision_registration(path: Path) -> FixRevisionRegistration:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Fix-revision registration must be a mapping.")
    revision = str(raw.get("frozen_revision") or "")
    if _REVISION_RE.fullmatch(revision) is None:
        raise ValueError("Fix-revision registration has an invalid frozen revision.")
    allowlist = raw.get("allowlist") or {}
    if not isinstance(allowlist, dict):
        raise ValueError("Fix-revision allowlist must be a mapping of path to rationale.")
    for rel_path, rationale in allowlist.items():
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"Allowlisted change lacks a rationale: {rel_path}.")
    return FixRevisionRegistration(revision, MappingProxyType(dict(allowlist)))


def require_fix_revision_checkout(
    repo_root: Path,
    snapshot: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    registration: FixRevisionRegistration,
    evaluation_surface: Iterable[str],
) -> dict[str, Any]:
    frozen = str(snapshot.get("code_revision") or "")
    if _REVISION_RE.fullmatch(frozen) is None:
        raise ValueError("Frozen source revision is invalid.")
    if registration.frozen_revision != frozen:
        raise ValueError("Registration names a different frozen revision than the claim.")
    head = _git(repo_root, "rev-parse", "HEAD").stdout.strip()
    ancestry = _git(repo_root, "merge-base", "--is-ancestor", frozen, head, check=False)
    if ancestry.returncode != 0:
        raise ValueError("Execution revision does not descend from the frozen revision.")
    status = _git(repo_root, "status", "--porcelain=v1", "--untracked-files=all", "--ignored=no")
    if status.stdout:
        raise ValueError("Fix-revision calibration requires a clean checkout.")

    changed = set(_git(repo_root, "diff", "--name-only", frozen, head).stdout.split())
    surface_changes = sorted(changed & set(evaluation_surface))
    unregistered = [path for path in surface_changes if path not in registration.allowlist]
    if unregistered:
        raise ValueError(
            "Unregistered evaluation-surface changes: " + ", ".join(unregistered) + "."
        )
    stale = sorted(set(registration.allowlist) - set(surface_changes))
    if stale:
        raise ValueError("Registration has stale allowlist entries: " + ", ".join(stale) + ".")

    scoring_sha256 = hashlib.sha256((Path(repo_root) / _SCORING_PATH).read_bytes()).hexdigest()
    if scoring_sha256 != snapshot.get("scoring_fingerprint"):
        raise ValueError("Current scoring implementation drifted from the claim.")
    criteria = [case.get("success_criteria") for case in cases]
    if canonical_sha256(criteria) != snapshot.get("predicate_fingerprint"):
        raise ValueError("Current predicate inputs drifted from the claim.")
    return {
        "gate": "registered_fix_revision_v1",
        "frozen_revision": frozen,
        "execution_revision": head,
        "allowlisted_changes": surface_changes,
        "allowlist_rationales": {path: registration.allowlist[path] for path in surface_changes},
    }


def evaluator_import_closure(repo_root: Path) -> tuple[str, ...]:
    """Repo-relative files imported by the baseline evaluator, in a fresh interpreter."""
    root = Path(repo_root).resolve()
    script = (
        "import json, sys\n"
        f"for name in {list(_CLOSURE_ROOT_MODULES)!r}: __import__(name)\n"
        "print(json.dumps(sorted({getattr(m, '__file__', None) or '' "
        "for m in list(sys.modules.values())})))\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", script],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError("Could not resolve the evaluator import closure.")
    files = json.loads(result.stdout.strip().splitlines()[-1])
    closure = set()
    for name in files:
        if not name:
            continue
        path = Path(name).resolve()
        if path.is_relative_to(root):
            closure.add(path.relative_to(root).as_posix())
    return tuple(sorted(closure))


def _git(
    repo_root: Path, *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args], cwd=repo_root, check=False, capture_output=True, text=True
    )
    if check and result.returncode != 0:
        raise ValueError(f"Git provenance check failed: {' '.join(args)}.")
    return result


__all__ = [
    "FixRevisionRegistration",
    "evaluator_import_closure",
    "load_fix_revision_registration",
    "require_fix_revision_checkout",
]

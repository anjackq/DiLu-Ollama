from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Mapping

from ..path_utils import read_json_object_strict
from ._sealing_models import StressV3SealBundle


def assert_private_root_ignored(
    private_root: Path,
    *,
    repo_root: Path,
) -> None:
    root = repo_root.resolve(strict=True)
    target = private_root.resolve(strict=False)
    try:
        relative = target.relative_to(root)
    except ValueError as error:
        raise ValueError(
            "Private output root must remain inside the repository."
        ) from error
    probe = relative / "sealed_cases.private.json"
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", probe.as_posix()],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError("Private output root is not protected by git ignore rules.")


def write_bundle(
    bundle: StressV3SealBundle,
    *,
    private_output_root: Path,
    audit_output_root: Path,
    public_output_root: Path,
    require_ignored_private_root: bool,
    repo_root: Path | None,
) -> dict[str, Path]:
    private_root = private_output_root.resolve(strict=False)
    audit_root = audit_output_root.resolve(strict=False)
    public_root = public_output_root.resolve(strict=False)
    _require_separate_roots(private_root, audit_root, public_root)
    if require_ignored_private_root:
        if repo_root is None:
            raise ValueError(
                "repo_root is required to verify private output ignore rules."
            )
        assert_private_root_ignored(private_root, repo_root=repo_root)
    paths = {
        "candidate_bundle_private": private_root / "candidate_bundle.private.json",
        "candidate_validation_private": private_root
        / "candidate_validation.private.json",
        "shortcut_matrix_private": private_root / "shortcut_matrix.private.json",
        "sealed_cases_private": private_root / "sealed_cases.private.json",
        "audit_summary": audit_root / "validation_summary.json",
        "development_cases": public_root / "development_cases.json",
        "public_seal": public_root / "STRESS_V3_SEAL.json",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Stress V3 sealing refuses to overwrite an artifact.")
    documents = {
        "candidate_bundle_private": bundle.candidate_bundle_private_document,
        "candidate_validation_private": bundle.candidate_validation_private_document,
        "shortcut_matrix_private": bundle.shortcut_matrix_private_document,
        "sealed_cases_private": bundle.private_sealed_document,
        "audit_summary": bundle.audit_summary,
        "development_cases": bundle.development_document,
        "public_seal": bundle.public_seal,
    }
    for name, path in paths.items():
        _write_json_new(path, documents[name])
    return paths


def read_bundle_outputs(
    *,
    private_output_root: Path,
    audit_output_root: Path,
    public_output_root: Path,
) -> dict[str, dict[str, object]]:
    paths = {
        "candidate_bundle_private": private_output_root
        / "candidate_bundle.private.json",
        "candidate_validation_private": private_output_root
        / "candidate_validation.private.json",
        "shortcut_matrix_private": private_output_root / "shortcut_matrix.private.json",
        "sealed_cases_private": private_output_root / "sealed_cases.private.json",
        "audit_summary": audit_output_root / "validation_summary.json",
        "development_cases": public_output_root / "development_cases.json",
        "public_seal": public_output_root / "STRESS_V3_SEAL.json",
    }
    return {
        name: read_json_object_strict(path, artifact_name=name)
        for name, path in paths.items()
    }


def expected_bundle_documents(
    bundle: StressV3SealBundle,
) -> dict[str, Mapping[str, object]]:
    return {
        "candidate_bundle_private": bundle.candidate_bundle_private_document,
        "candidate_validation_private": bundle.candidate_validation_private_document,
        "shortcut_matrix_private": bundle.shortcut_matrix_private_document,
        "sealed_cases_private": bundle.private_sealed_document,
        "audit_summary": bundle.audit_summary,
        "development_cases": bundle.development_document,
        "public_seal": bundle.public_seal,
    }


def _write_json_new(path: Path, document: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(
            document,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    descriptor: int | None = None
    try:
        descriptor = os.open(path, flags, 0o600)
        written = os.write(descriptor, encoded)
        if written != len(encoded):
            raise OSError(f"Partial Stress V3 artifact write: {written}/{len(encoded)}")
        os.fsync(descriptor)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _require_separate_roots(*roots: Path) -> None:
    if len(set(roots)) != len(roots):
        raise ValueError("Private, audit, and public output roots must be distinct.")
    for left in roots:
        for right in roots:
            if left != right and (left in right.parents or right in left.parents):
                raise ValueError("Stress V3 output roots must not contain each other.")


__all__ = [
    "assert_private_root_ignored",
    "expected_bundle_documents",
    "read_bundle_outputs",
    "write_bundle",
]

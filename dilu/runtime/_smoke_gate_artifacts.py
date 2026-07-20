from __future__ import annotations

import csv
import importlib.metadata
import os
import platform
import re
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil

from .path_utils import write_json_atomic
from .protocol_locks import document_sha256, file_sha256

if TYPE_CHECKING:
    from .smoke_gates import EnvironmentInventory, S0PreflightBundle, SourceState


_SECRET_KEYS = {
    "api_key",
    "password",
    "secret",
    "access_token",
    "auth_token",
    "authorization",
    "credentials",
    "private_key",
}
_WINDOWS_ABSOLUTE = re.compile(r"^[A-Za-z]:[\\/]")
_PACKAGE_NAMES = (
    "jsonschema",
    "PyYAML",
    "requests",
    "psutil",
    "numpy",
    "gymnasium",
    "highway-env",
)
_S0_ARTIFACT_FILENAMES = (
    "resolved_conditions.csv",
    "model_preflight.json",
    "environment_inventory.json",
    "s0_gates.json",
    "s0_preflight.json",
    "S0_MANIFEST.json",
)


def reject_secret_like_keys(value: Any, *, _path: str = "root") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = str(key).strip().lower().replace("-", "_")
            if normalized in _SECRET_KEYS:
                raise ValueError(f"Artifact contains secret-like key at {_path}.{key}.")
            reject_secret_like_keys(item, _path=f"{_path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            reject_secret_like_keys(item, _path=f"{_path}[{index}]")
        return
    if isinstance(value, str) and (
        _WINDOWS_ABSOLUTE.match(value) or value.startswith("/")
    ):
        raise ValueError(f"Artifact contains an absolute local path at {_path}.")


def collect_static_environment(*, ollama_version: str | None) -> "EnvironmentInventory":
    from .smoke_gates import EnvironmentInventory

    packages = []
    for name in _PACKAGE_NAMES:
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = "not_installed"
        packages.append((name, version))
    inventory = EnvironmentInventory(
        python_version=platform.python_version(),
        python_implementation=platform.python_implementation(),
        os_name=platform.system() or "unknown",
        os_release=platform.release() or "unknown",
        machine=platform.machine() or "unknown",
        processor=platform.processor() or "unknown",
        physical_cpu_count=psutil.cpu_count(logical=False),
        logical_cpu_count=psutil.cpu_count(logical=True),
        memory_total_bytes=int(psutil.virtual_memory().total),
        packages=tuple(packages),
        ollama_version=ollama_version,
        ollama_status=("provided_static" if ollama_version else "deferred_to_s1"),
    )
    reject_secret_like_keys(inventory.to_dict())
    return inventory


def collect_git_source_state(repo_root: Path) -> "SourceState":
    from .smoke_gates import SourceState

    root = Path(repo_root).resolve(strict=True)
    revision = _git_text(root, "rev-parse", "HEAD")
    tracked_dirty = _git_lines(root, "diff", "--name-only", "HEAD", "--")
    untracked = _git_lines(
        root,
        "ls-files",
        "--others",
        "--exclude-standard",
    )
    dirty_paths = tuple(sorted(set((*tracked_dirty, *untracked))))
    dirty_records = [_source_file_record(root, path) for path in dirty_paths]
    dirty_patch_sha256 = (
        document_sha256(
            {
                "base_revision": revision,
                "dirty_records": dirty_records,
            }
        )
        if dirty_records
        else None
    )
    code_fingerprint_sha256 = document_sha256(
        {
            "revision": revision,
            "dirty_patch_sha256": dirty_patch_sha256,
        }
    )
    test_paths = tuple(
        sorted(
            set(
                _git_lines(root, "ls-files", "tests")
                + tuple(path for path in untracked if path.startswith("tests/"))
            )
        )
    )
    test_fingerprint_sha256 = document_sha256(
        {
            "tests": [_source_file_record(root, path) for path in test_paths],
        }
    )
    return SourceState(
        revision=revision,
        dirty_paths=dirty_paths,
        dirty_patch_sha256=dirty_patch_sha256,
        code_fingerprint_sha256=code_fingerprint_sha256,
        test_fingerprint_sha256=test_fingerprint_sha256,
    )


def write_s0_artifacts(
    bundle: "S0PreflightBundle",
    root: Path,
) -> dict[str, Path]:
    if not bundle.passed:
        raise ValueError("S0 preflight is blocked; no artifacts were written.")
    root = Path(root)
    ensure_s0_artifact_targets_absent(root)
    root.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "resolved_conditions.csv": root / "resolved_conditions.csv",
        "model_preflight.json": root / "model_preflight.json",
        "environment_inventory.json": root / "environment_inventory.json",
        "s0_gates.json": root / "s0_gates.json",
        "s0_preflight.json": root / "s0_preflight.json",
    }
    _write_conditions_csv(
        artifacts["resolved_conditions.csv"],
        [item.to_dict() for item in bundle.resolved_conditions],
    )
    write_json_atomic(str(artifacts["model_preflight.json"]), bundle.model_preflight)
    write_json_atomic(
        str(artifacts["environment_inventory.json"]), bundle.environment.to_dict()
    )
    write_json_atomic(
        str(artifacts["s0_gates.json"]),
        {
            "artifact_type": "smoke_gate_bundle_v1",
            "stage": "S0",
            "status": "passed",
            "gates": [item.to_dict() for item in bundle.gates],
        },
    )
    write_json_atomic(str(artifacts["s0_preflight.json"]), bundle.to_dict())
    manifest_path = root / "S0_MANIFEST.json"
    write_json_atomic(
        str(manifest_path),
        {
            "artifact_type": "s0_manifest_v1",
            "status": "passed",
            "model_calls": 0,
            "simulator_episodes": 0,
            "source_state_sha256": document_sha256(bundle.source_state.to_dict()),
            "artifacts": [
                {
                    "relative_path": name,
                    "sha256": file_sha256(path),
                }
                for name, path in artifacts.items()
            ],
        },
    )
    artifacts["S0_MANIFEST.json"] = manifest_path
    return artifacts


def ensure_s0_artifact_targets_absent(root: Path) -> None:
    root = Path(root)
    existing = [name for name in _S0_ARTIFACT_FILENAMES if (root / name).exists()]
    if existing:
        joined = ", ".join(existing)
        raise FileExistsError(f"S0 artifact targets already exist: {joined}")


def _write_conditions_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("Resolved conditions cannot be empty.")
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            delete=False,
            dir=path.parent,
            suffix=".tmp",
        ) as handle:
            temporary_path = handle.name
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _source_file_record(root: Path, relative_path: str) -> dict[str, str]:
    normalized = relative_path.replace("\\", "/")
    target = (root / normalized).resolve()
    try:
        target.relative_to(root)
    except ValueError as error:
        raise ValueError("Git reported a path outside the repository.") from error
    if not target.exists():
        return {"relative_path": normalized, "state": "deleted"}
    if not target.is_file():
        raise ValueError(f"Git source path is not a regular file: {normalized}")
    return {
        "relative_path": normalized,
        "state": "present",
        "sha256": file_sha256(target),
    }


def _git_lines(root: Path, *arguments: str) -> tuple[str, ...]:
    output = _git_text(root, *arguments)
    if not output:
        return ()
    return tuple(
        line.strip().replace("\\", "/") for line in output.splitlines() if line.strip()
    )


def _git_text(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return completed.stdout.strip()


__all__ = [
    "collect_git_source_state",
    "collect_static_environment",
    "ensure_s0_artifact_targets_absent",
    "reject_secret_like_keys",
    "write_s0_artifacts",
]

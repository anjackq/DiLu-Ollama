from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from ._scientific_runtime_binding import VerifiedRuntimeLockBinding
from ._scientific_trace_hashing import capability_snapshot_sha256
from .protocol_locks import document_sha256, file_sha256


_BUNDLE_FIELDS = {
    "artifact_type",
    "schema_version",
    "status",
    "science_lock_sha256",
    "s0_preflight_sha256",
    "s1_preflight_sha256",
    "parent_runtime_protocol_lock_sha256",
    "benchmark_fingerprint",
    "code_revision",
    "binding_count",
    "conditions",
    "bindings",
    "content_sha256",
}
_ENTRY_FIELDS = {
    "model_slot",
    "condition_id",
    "binding_path",
    "binding_artifact_sha256",
    "authorization_path",
    "authorization_artifact_sha256",
}


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    if set(manifest) != _BUNDLE_FIELDS:
        raise ValueError("Runtime binding manifest fields drifted.")
    body = {key: value for key, value in manifest.items() if key != "content_sha256"}
    if (
        manifest["artifact_type"] != "smoke_runtime_binding_bundle_v1"
        or manifest["schema_version"] != 1
        or manifest["status"] != "passed"
        or manifest["content_sha256"] != document_sha256(body)
    ):
        raise ValueError("Runtime binding manifest did not verify.")
    entries = manifest["bindings"]
    if not isinstance(entries, list) or manifest["binding_count"] != 32:
        raise ValueError("Runtime binding manifest requires 32 entries.")
    identities = []
    for entry in entries:
        if not isinstance(entry, Mapping) or set(entry) != _ENTRY_FIELDS:
            raise ValueError("Runtime binding manifest entry fields drifted.")
        identities.append((entry["model_slot"], entry["condition_id"]))
    expected = {
        (slot, f"c{index:03b}")
        for slot in ("M1", "M2", "M3", "M4")
        for index in range(8)
    }
    if len(identities) != 32 or set(identities) != expected:
        raise ValueError("Runtime binding manifest coverage drifted.")


def verify_manifest_parents(
    *,
    manifest: Mapping[str, Any],
    science_lock: Mapping[str, Any],
    s0_preflight: Mapping[str, Any],
    s1_preflight: Mapping[str, Any],
    runtime_protocol_lock_path: Path,
) -> None:
    expected = {
        "science_lock_sha256": document_sha256(science_lock),
        "s0_preflight_sha256": document_sha256(s0_preflight),
        "s1_preflight_sha256": document_sha256(s1_preflight),
        "parent_runtime_protocol_lock_sha256": file_sha256(runtime_protocol_lock_path),
    }
    for field, value in expected.items():
        if manifest[field] != value:
            label = field.replace("_sha256", "").replace("_", " ")
            raise ValueError(f"Runtime binding {label} did not verify.")
    if s1_preflight.get("s0_preflight_sha256") != document_sha256(s0_preflight):
        raise ValueError("S1 preflight lineage to S0 did not verify.")
    if manifest["conditions"] != s0_preflight.get("resolved_conditions"):
        raise ValueError("Runtime binding condition inventory drifted from S0.")


def binding_entry(
    manifest: Mapping[str, Any], model_slot: str, condition_id: str
) -> Mapping[str, Any]:
    matches = [
        item
        for item in manifest["bindings"]
        if item["model_slot"] == model_slot and item["condition_id"] == condition_id
    ]
    if len(matches) != 1:
        raise ValueError("Requested runtime binding is not uniquely available.")
    return matches[0]


def verified_artifact_path(
    root: Path, relative: object, expected_sha256: object, label: str
) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"Runtime binding {label} path is invalid.")
    candidate = PurePosixPath(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"Runtime binding {label} path escaped the campaign root.")
    path = (root / candidate).resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"Runtime binding {label} path escaped the campaign root."
        ) from error
    if file_sha256(path) != expected_sha256:
        raise ValueError(f"Runtime binding {label} artifact did not verify.")
    return path


def verify_loaded_binding(
    *,
    binding: VerifiedRuntimeLockBinding,
    model_slot: str,
    condition_id: str,
    manifest: Mapping[str, Any],
    runtime_lock: Mapping[str, Any],
    s0_preflight: Mapping[str, Any],
) -> None:
    models = {item["model_slot"]: item for item in runtime_lock["model_bindings"]}
    model = models.get(model_slot)
    conditions = {
        item["condition_id"]: item for item in s0_preflight["resolved_conditions"]
    }
    condition = conditions.get(condition_id)
    transport = runtime_lock["runtime_contract"]["transport"]
    schema = runtime_lock["runtime_contract"]["schema"]
    if model is None or condition is None:
        raise ValueError("Runtime binding identity is outside the frozen panel.")
    capability_evidence = {
        "capability_model_tag": model["model_tag"],
        "capability_model_digest": model["model_digest"],
        "capability_native_endpoint": transport["native_endpoint"],
        "capability_supported_think_modes": [
            transport["think_mode_by_model"][model_slot]
        ],
        "seed_verified": True,
        "schema_verified": True,
        "capability_probe_id": f"s1-{model_slot.lower()}-native-probe",
        "capability_artifact_sha256": model["capability_artifact_sha256"],
        "schema_mechanism": schema["mechanism"],
    }
    expected = {
        "condition_id": condition_id,
        "config_sha256": condition["config_sha256"],
        "prompt_sha256": condition["prompt_sha256"],
        "model_tag": model["model_tag"],
        "model_digest": model["model_digest"],
        "native_endpoint": transport["native_endpoint"],
        "think_mode": transport["think_mode_by_model"][model_slot],
        "capability_artifact_sha256": model["capability_artifact_sha256"],
        "capability_snapshot_sha256": capability_snapshot_sha256(capability_evidence),
        "trace_schema_sha256": runtime_lock["trace_schema_sha256"],
        "benchmark_fingerprint": manifest["benchmark_fingerprint"],
        "code_revision": manifest["code_revision"],
    }
    if binding.to_dict() != expected:
        raise ValueError("Loaded runtime binding drifted from its parent evidence.")


__all__ = [
    "binding_entry",
    "validate_manifest",
    "verified_artifact_path",
    "verify_loaded_binding",
    "verify_manifest_parents",
]

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from jsonschema import ValidationError, validate

from .path_utils import read_json_object_strict, write_json_atomic


SHA256_PREFIX = "sha256:"
LOCK_TYPES = {
    "scientific_protocol_lock_v1",
    "runtime_protocol_lock_v1",
    "protocol_frozen_v1",
}
FINGERPRINT_FIELDS = (
    "prompt_sha256",
    "config_sha256",
    "transport_sha256",
    "benchmark_sha256",
    "test_fingerprint_sha256",
)
SCHEMA_FILENAMES = {
    "scientific_protocol_lock_v1": "scientific_protocol_lock.schema.json",
    "runtime_protocol_lock_v1": "runtime_protocol_lock.schema.json",
    "protocol_frozen_v1": "protocol_frozen.schema.json",
}


def canonical_json_bytes(value: Any) -> bytes:
    try:
        encoded = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Canonical JSON values must be finite and serializable."
        ) from error
    return encoded.encode("utf-8")


def document_sha256(value: Any) -> str:
    return SHA256_PREFIX + hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return SHA256_PREFIX + digest


@dataclass(frozen=True)
class ArtifactReference:
    relative_path: str
    sha256: str

    def __post_init__(self) -> None:
        normalized = self.relative_path.replace("\\", "/")
        candidate = PurePosixPath(normalized)
        if (
            not normalized
            or candidate.is_absolute()
            or (len(normalized) >= 3 and normalized[1:3] == ":/")
            or ".." in candidate.parts
            or normalized != candidate.as_posix()
        ):
            raise ValueError("Artifact path must be a normalized relative path.")
        _require_sha256("sha256", self.sha256)

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        *,
        relative_to: str | os.PathLike[str],
    ) -> "ArtifactReference":
        resolved_path = Path(path).resolve(strict=True)
        resolved_root = Path(relative_to).resolve(strict=True)
        try:
            relative_path = resolved_path.relative_to(resolved_root).as_posix()
        except ValueError as error:
            raise ValueError(
                "Artifact path must be relative to the manifest root."
            ) from error
        return cls(relative_path=relative_path, sha256=file_sha256(resolved_path))

    def to_dict(self) -> dict[str, str]:
        return {"relative_path": self.relative_path, "sha256": self.sha256}


def verify_artifact_reference(
    reference: ArtifactReference,
    *,
    root: str | os.PathLike[str],
) -> Path:
    path = Path(root).resolve(strict=True) / PurePosixPath(reference.relative_path)
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(Path(root).resolve(strict=True))
    except ValueError as error:
        raise ValueError("Artifact reference escaped its manifest root.") from error
    if not resolved.is_file() or file_sha256(resolved) != reference.sha256:
        raise ValueError(f"Artifact checksum did not verify: {reference.relative_path}")
    return resolved


def build_scientific_protocol_lock(
    *,
    spec: Mapping[str, Any],
    sensitivity_sha256: str,
) -> dict[str, Any]:
    _require_sha256("sensitivity_sha256", sensitivity_sha256)
    model_slots = _require_model_slots(spec.get("model_slots"))
    gates = spec.get("composite_gates")
    if not isinstance(gates, list) or len(gates) != 12:
        raise ValueError("Science specification must define 12 composite gates.")
    contrast_ids = _contrast_ids(gates)
    body = {
        "artifact_type": "scientific_protocol_lock_v1",
        "schema_version": 1,
        "protocol_id": _require_text("protocol_id", spec.get("protocol_id")),
        "spec_sha256": document_sha256(spec),
        "sensitivity_sha256": sensitivity_sha256,
        "model_slots": model_slots,
        "contrast_ids": contrast_ids,
        "science": dict(spec),
    }
    return _seal_document(body)


def build_runtime_protocol_lock(
    *,
    science_lock: Mapping[str, Any],
    preflight: Mapping[str, Any],
) -> dict[str, Any]:
    _require_lock_type(science_lock, "scientific_protocol_lock_v1")
    verify_lock_document(science_lock)
    if preflight.get("artifact_type") != "model_preflight_v1":
        raise ValueError("Runtime lock requires artifact_type model_preflight_v1.")
    if preflight.get("status") != "passed":
        raise ValueError("Runtime lock requires a passed S1 preflight.")
    if preflight.get("probe_count") != 20:
        raise ValueError("Runtime lock requires exactly 20 probes.")
    bindings = preflight.get("model_bindings")
    slots = _require_model_slots(science_lock.get("model_slots"))
    if not isinstance(bindings, list) or len(bindings) != 4:
        raise ValueError("Runtime lock requires four model bindings.")
    bound_slots = []
    for binding in bindings:
        if not isinstance(binding, Mapping) or binding.get("probe_count") != 5:
            raise ValueError("Each runtime model binding requires five probes.")
        bound_slots.append(binding.get("model_slot"))
        _require_text("model_tag", binding.get("model_tag"))
        _require_sha256("model_digest", binding.get("model_digest"))
    if bound_slots != slots:
        raise ValueError("Runtime model bindings must preserve science-lock slots.")
    runtime_constants_sha256 = preflight.get("runtime_constants_sha256")
    trace_schema_sha256 = preflight.get("trace_schema_sha256")
    _require_sha256("runtime_constants_sha256", runtime_constants_sha256)
    _require_sha256("trace_schema_sha256", trace_schema_sha256)
    fingerprints = preflight.get("fingerprints")
    if not isinstance(fingerprints, Mapping) or set(fingerprints) != set(
        FINGERPRINT_FIELDS
    ):
        raise ValueError("Runtime preflight claim-bearing fingerprint fields drifted.")
    for field in FINGERPRINT_FIELDS:
        _require_sha256(field, fingerprints[field])
    body = {
        "artifact_type": "runtime_protocol_lock_v1",
        "schema_version": 1,
        "science_lock_sha256": document_sha256(science_lock),
        "preflight_sha256": document_sha256(preflight),
        "model_slots": slots,
        "model_bindings": [dict(item) for item in bindings],
        "runtime_constants_sha256": runtime_constants_sha256,
        "trace_schema_sha256": trace_schema_sha256,
        "fingerprints": dict(fingerprints),
        "runtime_contract": dict(preflight.get("runtime_contract", {})),
    }
    return _seal_document(body)


def verify_runtime_dependencies(
    runtime_lock: Mapping[str, Any],
    *,
    science_lock: Mapping[str, Any],
    preflight: Mapping[str, Any],
) -> None:
    _require_lock_type(runtime_lock, "runtime_protocol_lock_v1")
    verify_lock_document(runtime_lock)
    verify_lock_document(science_lock)
    if runtime_lock.get("science_lock_sha256") != document_sha256(science_lock):
        raise ValueError("Runtime lock science-lock dependency drifted.")
    if runtime_lock.get("preflight_sha256") != document_sha256(preflight):
        raise ValueError("Runtime lock preflight dependency drifted.")


def verify_frozen_dependencies(
    frozen_protocol: Mapping[str, Any],
    *,
    science_lock: Mapping[str, Any],
    runtime_lock: Mapping[str, Any],
    benchmark_seal: Mapping[str, Any],
    smoke_pass: Mapping[str, Any],
) -> None:
    _require_lock_type(frozen_protocol, "protocol_frozen_v1")
    verify_lock_document(frozen_protocol)
    expected = {
        "science_lock_sha256": document_sha256(science_lock),
        "runtime_lock_sha256": document_sha256(runtime_lock),
        "benchmark_seal_sha256": document_sha256(benchmark_seal),
        "smoke_pass_sha256": document_sha256(smoke_pass),
    }
    labels = {
        "science_lock_sha256": "science lock",
        "runtime_lock_sha256": "runtime lock",
        "benchmark_seal_sha256": "benchmark seal",
        "smoke_pass_sha256": "smoke PASS",
    }
    for field, digest in expected.items():
        if frozen_protocol.get(field) != digest:
            raise ValueError(f"Frozen protocol {labels[field]} dependency drifted.")


def build_frozen_protocol(
    *,
    science_lock: Mapping[str, Any],
    runtime_lock: Mapping[str, Any],
    benchmark_seal: Mapping[str, Any],
    smoke_pass: Mapping[str, Any],
    run_order: Sequence[str],
    requested_contrast_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    _require_lock_type(science_lock, "scientific_protocol_lock_v1")
    _require_lock_type(runtime_lock, "runtime_protocol_lock_v1")
    verify_lock_document(science_lock)
    verify_lock_document(runtime_lock)
    science_sha256 = document_sha256(science_lock)
    if runtime_lock.get("science_lock_sha256") != science_sha256:
        raise ValueError("Runtime lock does not bind the supplied science lock.")
    if benchmark_seal.get("artifact_type") != "stress_v3_seal_v1":
        raise ValueError("Final freeze requires artifact_type stress_v3_seal_v1.")
    if benchmark_seal.get("status") != "passed":
        raise ValueError("Final freeze requires a verified benchmark seal.")
    if smoke_pass.get("artifact_type") != "smoke_pass_v1":
        raise ValueError("Final freeze requires artifact_type smoke_pass_v1.")
    if smoke_pass.get("status") != "passed":
        raise ValueError("Final freeze requires verified smoke PASS evidence.")
    contrast_ids = list(science_lock.get("contrast_ids", []))
    if (
        requested_contrast_ids is not None
        and list(requested_contrast_ids) != contrast_ids
    ):
        raise ValueError("Final freeze can bind only existing contrast definitions.")
    slots = _require_model_slots(science_lock.get("model_slots"))
    if list(run_order) != slots:
        raise ValueError("Run order must contain each frozen model slot exactly once.")
    body = {
        "artifact_type": "protocol_frozen_v1",
        "schema_version": 1,
        "science_lock_sha256": science_sha256,
        "runtime_lock_sha256": document_sha256(runtime_lock),
        "benchmark_seal_sha256": document_sha256(benchmark_seal),
        "smoke_pass_sha256": document_sha256(smoke_pass),
        "contrast_ids": contrast_ids,
        "run_order": list(run_order),
    }
    return _seal_document(body)


def write_lock_document(
    path: str | os.PathLike[str], document: Mapping[str, Any]
) -> str:
    verify_lock_document(document)
    return write_json_atomic(os.fspath(path), dict(document))


def verify_lock_document(
    value: Mapping[str, Any] | str | os.PathLike[str],
) -> dict[str, Any]:
    if isinstance(value, (str, os.PathLike)):
        document = read_json_object_strict(value, artifact_name="Protocol lock")
    else:
        document = dict(value)
    if document.get("artifact_type") not in LOCK_TYPES:
        raise ValueError("Artifact is not a recognized protocol lock.")
    observed = document.get("content_sha256")
    _require_sha256("content_sha256", observed)
    body = {key: item for key, item in document.items() if key != "content_sha256"}
    if observed != document_sha256(body):
        raise ValueError("Protocol lock content hash did not verify.")
    schema_path = (
        Path(__file__).resolve().parents[2]
        / "schemas"
        / "iclr2027"
        / SCHEMA_FILENAMES[document["artifact_type"]]
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    try:
        validate(instance=document, schema=schema)
    except ValidationError as error:
        raise ValueError(
            f"Protocol lock schema validation failed: {error.message}"
        ) from error
    return document


def _seal_document(body: Mapping[str, Any]) -> dict[str, Any]:
    document = dict(body)
    document["content_sha256"] = document_sha256(document)
    return document


def _require_lock_type(value: Mapping[str, Any], expected: str) -> None:
    if value.get("artifact_type") != expected:
        label = expected.replace("_v1", "").replace("_", " ")
        raise ValueError(f"Expected a verified {label}.")


def _require_model_slots(value: Any) -> list[str]:
    expected = ["M1", "M2", "M3", "M4"]
    if value != expected:
        raise ValueError("Model slots must be the immutable sequence M1..M4.")
    return expected


def _contrast_ids(gates: Sequence[Mapping[str, Any]]) -> list[str]:
    identifiers = [item.get("gate_id") for item in gates]
    if any(not isinstance(item, str) or not item for item in identifiers):
        raise ValueError("Every composite gate requires a canonical gate_id.")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Composite gate IDs must be unique.")
    return list(identifiers)


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")
    return value


def _require_sha256(name: str, value: Any) -> None:
    if (
        not isinstance(value, str)
        or not value.startswith(SHA256_PREFIX)
        or len(value) != len(SHA256_PREFIX) + 64
        or any(character not in "0123456789abcdef" for character in value[7:])
    ):
        raise ValueError(f"{name} must be a full sha256 digest.")


__all__ = [
    "ArtifactReference",
    "build_frozen_protocol",
    "build_runtime_protocol_lock",
    "build_scientific_protocol_lock",
    "canonical_json_bytes",
    "document_sha256",
    "file_sha256",
    "verify_artifact_reference",
    "verify_frozen_dependencies",
    "verify_lock_document",
    "verify_runtime_dependencies",
    "write_lock_document",
]

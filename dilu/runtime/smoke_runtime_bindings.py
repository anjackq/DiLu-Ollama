from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._scientific_runtime_binding import (
    RuntimeLockBinding,
    ScientificEpisodeIdentity,
    VerifiedRuntimeLockBinding,
    load_verified_runtime_lock_binding,
)
from ._smoke_gate_resolution import build_condition_rows, resolve_s0_conditions
from ._smoke_runtime_binding_validation import (
    binding_entry as _binding_entry,
    validate_manifest as _validate_manifest,
    verified_artifact_path as _verified_artifact_path,
    verify_loaded_binding as _verify_loaded_binding,
    verify_manifest_parents as _verify_manifest_parents,
)
from .path_utils import read_json_object_strict, write_json_atomic
from .protocol_locks import (
    document_sha256,
    file_sha256,
    verify_lock_document,
    verify_runtime_dependencies,
)
from .scientific_transport_types import (
    SCHEMA_MECHANISM,
    ScientificTransportCapabilities,
)
from .transport_probe import ModelProbeReport


def write_smoke_runtime_binding_bundle(
    *,
    root: Path,
    science_lock: Mapping[str, Any],
    s0_preflight: Mapping[str, Any],
    s1_preflight: Mapping[str, Any],
    runtime_protocol_lock_path: Path,
    protocol_constants: Mapping[str, Any],
    reports: Sequence[ModelProbeReport],
) -> dict[str, Path]:
    root = Path(root).resolve(strict=True)
    target = root / "runtime_bindings"
    if target.exists():
        raise FileExistsError(f"Runtime binding bundle already exists: {target}")
    runtime_path = Path(runtime_protocol_lock_path).resolve(strict=True)
    if runtime_path != root / "RUNTIME_PROTOCOL_LOCK.json":
        raise ValueError("Runtime protocol lock must be the S1 campaign artifact.")

    runtime_lock = verify_lock_document(runtime_path)
    verified_science, conditions, ordered_reports = _validated_inputs(
        science_lock=science_lock,
        runtime_lock=runtime_lock,
        protocol_constants=protocol_constants,
        s0_preflight=s0_preflight,
        s1_preflight=s1_preflight,
        reports=reports,
    )
    benchmark_fingerprint = str(s1_preflight["fingerprints"]["benchmark_sha256"])
    code_revision = str(s0_preflight["source_state"]["code_fingerprint_sha256"])

    staging = Path(tempfile.mkdtemp(prefix=".runtime_bindings.", dir=root))
    try:
        entries = _write_binding_entries(
            staging=staging,
            conditions=conditions,
            reports=ordered_reports,
            benchmark_fingerprint=benchmark_fingerprint,
            code_revision=code_revision,
        )
        body = {
            "artifact_type": "smoke_runtime_binding_bundle_v1",
            "schema_version": 1,
            "status": "passed",
            "science_lock_sha256": document_sha256(verified_science),
            "s0_preflight_sha256": document_sha256(s0_preflight),
            "s1_preflight_sha256": document_sha256(s1_preflight),
            "parent_runtime_protocol_lock_sha256": file_sha256(runtime_path),
            "benchmark_fingerprint": benchmark_fingerprint,
            "code_revision": code_revision,
            "binding_count": len(entries),
            "conditions": list(build_condition_rows(conditions)),
            "bindings": entries,
        }
        manifest = {**body, "content_sha256": document_sha256(body)}
        write_json_atomic(str(staging / "MANIFEST.json"), manifest)
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {
        path.relative_to(root).as_posix(): path
        for path in sorted(target.rglob("*"))
        if path.is_file()
    }


def validate_smoke_runtime_binding_inputs(
    *,
    science_lock: Mapping[str, Any],
    runtime_lock: Mapping[str, Any],
    protocol_constants: Mapping[str, Any],
    s0_preflight: Mapping[str, Any],
    s1_preflight: Mapping[str, Any],
    reports: Sequence[ModelProbeReport],
) -> None:
    _validated_inputs(
        science_lock=science_lock,
        runtime_lock=runtime_lock,
        protocol_constants=protocol_constants,
        s0_preflight=s0_preflight,
        s1_preflight=s1_preflight,
        reports=reports,
    )


def load_smoke_runtime_binding(
    *,
    manifest_path: Path,
    science_lock_path: Path,
    s0_preflight_path: Path,
    s1_preflight_path: Path,
    runtime_protocol_lock_path: Path,
    model_slot: str,
    condition_id: str,
) -> VerifiedRuntimeLockBinding:
    manifest_path = Path(manifest_path).resolve(strict=True)
    root = manifest_path.parent.parent
    if manifest_path != root / "runtime_bindings" / "MANIFEST.json":
        raise ValueError("Runtime binding manifest must use its canonical location.")
    manifest = read_json_object_strict(
        manifest_path, artifact_name="Smoke runtime binding manifest"
    )
    _validate_manifest(manifest)

    science_lock = read_json_object_strict(
        science_lock_path, artifact_name="Scientific protocol lock"
    )
    s0_preflight = read_json_object_strict(
        s0_preflight_path, artifact_name="S0 preflight"
    )
    s1_preflight = read_json_object_strict(
        s1_preflight_path, artifact_name="S1 preflight"
    )
    runtime_path = Path(runtime_protocol_lock_path).resolve(strict=True)
    runtime_lock = verify_lock_document(runtime_path)
    verify_runtime_dependencies(
        runtime_lock,
        science_lock=science_lock,
        preflight=s1_preflight,
    )
    _verify_manifest_parents(
        manifest=manifest,
        science_lock=science_lock,
        s0_preflight=s0_preflight,
        s1_preflight=s1_preflight,
        runtime_protocol_lock_path=runtime_path,
    )
    entry = _binding_entry(manifest, model_slot, condition_id)
    binding_path = _verified_artifact_path(
        root, entry["binding_path"], entry["binding_artifact_sha256"], "binding"
    )
    authorization_path = _verified_artifact_path(
        root,
        entry["authorization_path"],
        entry["authorization_artifact_sha256"],
        "authorization",
    )
    binding = load_verified_runtime_lock_binding(
        runtime_lock_path=binding_path,
        authorization_path=authorization_path,
    )
    _verify_loaded_binding(
        binding=binding,
        model_slot=model_slot,
        condition_id=condition_id,
        manifest=manifest,
        runtime_lock=runtime_lock,
        s0_preflight=s0_preflight,
    )
    return binding


def _write_binding_entries(
    *,
    staging: Path,
    conditions: tuple[Any, ...],
    reports: tuple[ModelProbeReport, ...],
    benchmark_fingerprint: str,
    code_revision: str,
) -> list[dict[str, str]]:
    entries = []
    for report in reports:
        capabilities = _capabilities(report)
        for config in conditions:
            identity = ScientificEpisodeIdentity(
                campaign_id="s1_runtime_binding_capture",
                episode_attempt_id=(
                    f"s1-binding-{report.model.model_slot.lower()}-"
                    f"{config.condition_id()}"
                ),
                case_id="runtime-binding-capture",
                pair_id="runtime-binding-capture",
                template_id="runtime-binding-capture",
                replicate_id=0,
                simulator_seed=report.config.generation_seed,
                primary_snapshot_id="runtime-binding-capture",
                benchmark_fingerprint=benchmark_fingerprint,
                code_revision=code_revision,
            )
            binding = RuntimeLockBinding.from_runtime(
                harness_config=config,
                identity=identity,
                capabilities=capabilities,
            )
            relative_root = (
                Path("runtime_bindings")
                / report.model.model_slot
                / config.condition_id()
            )
            stage_root = staging / report.model.model_slot / config.condition_id()
            stage_root.mkdir(parents=True)
            binding_path = stage_root / "binding.json"
            authorization_path = stage_root / "authorization.json"
            write_json_atomic(str(binding_path), binding.to_dict())
            write_json_atomic(
                str(authorization_path),
                {
                    "artifact_type": "runtime_lock_authorization_v1",
                    "runtime_lock_sha256": file_sha256(binding_path),
                },
            )
            entries.append(
                {
                    "model_slot": report.model.model_slot,
                    "condition_id": config.condition_id(),
                    "binding_path": (relative_root / binding_path.name).as_posix(),
                    "binding_artifact_sha256": file_sha256(binding_path),
                    "authorization_path": (
                        relative_root / authorization_path.name
                    ).as_posix(),
                    "authorization_artifact_sha256": file_sha256(authorization_path),
                }
            )
    return entries


def _verified_conditions(
    *,
    protocol_constants: Mapping[str, Any],
    s0_preflight: Mapping[str, Any],
    s1_preflight: Mapping[str, Any],
) -> tuple[Any, ...]:
    if s1_preflight.get("status") != "passed":
        raise ValueError("Runtime bindings require a passed S1 preflight.")
    if s1_preflight.get("s0_preflight_sha256") != document_sha256(s0_preflight):
        raise ValueError("S1 preflight does not bind the supplied S0 preflight.")
    if s1_preflight.get("runtime_constants_sha256") != document_sha256(
        protocol_constants
    ):
        raise ValueError("S1 runtime constants drifted.")
    conditions = resolve_s0_conditions(protocol_constants)
    if list(build_condition_rows(conditions)) != s0_preflight.get(
        "resolved_conditions"
    ):
        raise ValueError("Resolved runtime conditions drifted from S0.")
    return conditions


def _verified_reports(
    reports: Sequence[ModelProbeReport],
    s1_preflight: Mapping[str, Any],
) -> tuple[ModelProbeReport, ...]:
    ordered = tuple(sorted(reports, key=lambda item: item.model.model_slot))
    if tuple(item.model.model_slot for item in ordered) != ("M1", "M2", "M3", "M4"):
        raise ValueError("Runtime bindings require one S1 report for M1..M4.")
    if not all(item.passed for item in ordered):
        raise ValueError("Runtime bindings require passed S1 model reports.")
    if [item.to_binding_dict() for item in ordered] != s1_preflight.get(
        "model_bindings"
    ):
        raise ValueError("S1 reports drifted from the runtime preflight.")
    for report in ordered:
        for record in report.probes:
            if (
                record.native_endpoint != report.config.native_endpoint
                or record.options != report.config.options
                or record.requested_think_mode != report.config.think_mode.value
                or record.effective_think_mode != report.config.think_mode.value
            ):
                raise ValueError("S1 probe evidence drifted from its report config.")
    return ordered


def _validated_inputs(
    *,
    science_lock: Mapping[str, Any],
    runtime_lock: Mapping[str, Any],
    protocol_constants: Mapping[str, Any],
    s0_preflight: Mapping[str, Any],
    s1_preflight: Mapping[str, Any],
    reports: Sequence[ModelProbeReport],
) -> tuple[dict[str, Any], tuple[Any, ...], tuple[ModelProbeReport, ...]]:
    verified_science = verify_lock_document(science_lock)
    verify_runtime_dependencies(
        runtime_lock,
        science_lock=verified_science,
        preflight=s1_preflight,
    )
    conditions = _verified_conditions(
        protocol_constants=protocol_constants,
        s0_preflight=s0_preflight,
        s1_preflight=s1_preflight,
    )
    ordered_reports = _verified_reports(reports, s1_preflight)
    expected_transport = conditions[0].transport
    expected_retry = conditions[0].retry_policy
    probe = ordered_reports[0].config
    if (
        probe.generation_seed != expected_transport.generation_seed_master
        or float(probe.temperature) != float(expected_transport.temperature)
        or probe.context_tokens != expected_transport.context_tokens
        or probe.max_output_tokens != expected_transport.max_output_tokens
        or float(probe.timeout_sec) != float(expected_transport.timeout_sec)
        or probe.think_mode is not expected_transport.think_mode
        or probe.retry_policy != expected_retry
    ):
        raise ValueError("S1 transport config drifted from the resolved harness.")
    return verified_science, conditions, ordered_reports


def _capabilities(report: ModelProbeReport) -> ScientificTransportCapabilities:
    return ScientificTransportCapabilities(
        model_tag=report.model.model_tag,
        model_digest=report.model.model_digest,
        native_endpoint=report.config.native_endpoint,
        supported_think_modes=(report.config.think_mode,),
        seed_verified=True,
        schema_verified=True,
        capability_probe_id=f"s1-{report.model.model_slot.lower()}-native-probe",
        capability_artifact_hash=report.to_binding_dict()["capability_artifact_sha256"],
        schema_mechanism=SCHEMA_MECHANISM,
    )


__all__ = [
    "load_smoke_runtime_binding",
    "validate_smoke_runtime_binding_inputs",
    "write_smoke_runtime_binding_bundle",
]

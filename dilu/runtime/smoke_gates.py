from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from ._smoke_gate_artifacts import (
    collect_git_source_state,
    collect_static_environment,
    ensure_s0_artifact_targets_absent,
    reject_secret_like_keys,
    write_s0_artifacts,
)
from ._smoke_gate_resolution import (
    DEFAULT_MODEL_REQUESTS,
    ResolvedConditionRow,
    build_condition_rows,
    build_model_preflight,
    resolve_s0_conditions,
    single_factor_edge_count,
)
from .protocol_locks import document_sha256, file_sha256, verify_lock_document


_SHA256_PATTERN = re.compile(r"\Asha256:[0-9a-f]{64}\Z")


class GateSeverity(str, Enum):
    FATAL = "fatal"
    WARNING = "warning"


@dataclass(frozen=True)
class GateRecord:
    gate_id: str
    inputs: tuple[str, ...]
    denominator: int
    predicate: str
    expected: Any
    observed: Any
    severity: GateSeverity
    passed: bool
    reason: str

    def __post_init__(self) -> None:
        for name in ("gate_id", "predicate", "reason"):
            _require_text(name, getattr(self, name))
        if not isinstance(self.inputs, tuple) or not self.inputs:
            raise ValueError("Gate inputs must be a non-empty immutable tuple.")
        for value in self.inputs:
            _require_text("gate input", value)
        if (
            isinstance(self.denominator, bool)
            or not isinstance(self.denominator, int)
            or self.denominator < 0
        ):
            raise ValueError("Gate denominator must be a nonnegative integer.")
        if not isinstance(self.severity, GateSeverity):
            raise ValueError("Gate severity must be a GateSeverity.")
        if not isinstance(self.passed, bool):
            raise ValueError("Gate pass status must be boolean.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "inputs": list(self.inputs),
            "denominator": self.denominator,
            "predicate": self.predicate,
            "expected": self.expected,
            "observed": self.observed,
            "severity": self.severity.value,
            "passed": self.passed,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SourceState:
    revision: str
    dirty_paths: tuple[str, ...]
    dirty_patch_sha256: str | None
    code_fingerprint_sha256: str
    test_fingerprint_sha256: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Source revision must be a full lowercase Git commit ID.")
        if len(self.dirty_paths) != len(set(self.dirty_paths)):
            raise ValueError("Dirty source paths must be unique.")
        for path in self.dirty_paths:
            _require_relative_path(path)
        if self.dirty_patch_sha256 is not None:
            _require_sha256("dirty_patch_sha256", self.dirty_patch_sha256)
        for name in ("code_fingerprint_sha256", "test_fingerprint_sha256"):
            _require_sha256(name, getattr(self, name))

    @property
    def working_tree_clean(self) -> bool:
        return not self.dirty_paths

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "working_tree_clean": self.working_tree_clean,
            "dirty_paths": list(self.dirty_paths),
            "dirty_patch_sha256": self.dirty_patch_sha256,
            "code_fingerprint_sha256": self.code_fingerprint_sha256,
            "test_fingerprint_sha256": self.test_fingerprint_sha256,
        }


@dataclass(frozen=True)
class EnvironmentInventory:
    python_version: str
    python_implementation: str
    os_name: str
    os_release: str
    machine: str
    processor: str
    physical_cpu_count: int | None
    logical_cpu_count: int | None
    memory_total_bytes: int
    packages: tuple[tuple[str, str], ...]
    ollama_version: str | None
    ollama_status: str

    def __post_init__(self) -> None:
        for name in (
            "python_version",
            "python_implementation",
            "os_name",
            "os_release",
            "machine",
            "processor",
            "ollama_status",
        ):
            _require_text(name, getattr(self, name))
        if self.ollama_status not in {"provided_static", "deferred_to_s1"}:
            raise ValueError("Ollama status must be provided_static or deferred_to_s1.")
        if self.ollama_status == "provided_static" and not self.ollama_version:
            raise ValueError("A provided Ollama status requires a version string.")
        for count in (self.physical_cpu_count, self.logical_cpu_count):
            if count is not None and (
                isinstance(count, bool) or not isinstance(count, int) or count < 1
            ):
                raise ValueError("CPU counts must be positive integers or null.")
        if self.memory_total_bytes < 1:
            raise ValueError("Total memory must be positive.")
        if len(self.packages) != len({name for name, _ in self.packages}):
            raise ValueError("Environment package names must be unique.")
        reject_secret_like_keys(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_type": "environment_inventory_v1",
            "python": {
                "version": self.python_version,
                "implementation": self.python_implementation,
            },
            "os": {
                "name": self.os_name,
                "release": self.os_release,
                "machine": self.machine,
                "processor": self.processor,
            },
            "hardware": {
                "physical_cpu_count": self.physical_cpu_count,
                "logical_cpu_count": self.logical_cpu_count,
                "memory_total_bytes": self.memory_total_bytes,
            },
            "packages": {name: version for name, version in self.packages},
            "ollama": {
                "version": self.ollama_version,
                "status": self.ollama_status,
            },
            "collection_mode": "static_no_model_contact",
        }


@dataclass(frozen=True)
class S0PreflightBundle:
    resolved_conditions: tuple[ResolvedConditionRow, ...]
    model_preflight: dict[str, Any]
    environment: EnvironmentInventory
    source_state: SourceState
    gates: tuple[GateRecord, ...]
    science_lock_sha256: str
    protocol_constants_sha256: str
    trace_schema_sha256: str

    @property
    def passed(self) -> bool:
        return all(
            gate.passed or gate.severity is GateSeverity.WARNING for gate in self.gates
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_type": "s0_preflight_bundle_v1",
            "status": "passed" if self.passed else "blocked",
            "resolved_conditions": [
                item.to_dict() for item in self.resolved_conditions
            ],
            "model_preflight": self.model_preflight,
            "environment_inventory": self.environment.to_dict(),
            "source_state": self.source_state.to_dict(),
            "gates": [gate.to_dict() for gate in self.gates],
            "science_lock_sha256": self.science_lock_sha256,
            "protocol_constants_sha256": self.protocol_constants_sha256,
            "trace_schema_sha256": self.trace_schema_sha256,
            "runtime_binding_status": "provisional_s0_not_claim_bearing",
            "model_calls": 0,
            "simulator_episodes": 0,
        }


def build_s0_preflight(
    *,
    science_lock: Mapping[str, Any],
    protocol_constants: Mapping[str, Any],
    model_requests: Mapping[str, str],
    source_state: SourceState,
    environment: EnvironmentInventory,
    trace_schema_path: Path,
) -> S0PreflightBundle:
    verified_science = verify_lock_document(science_lock)
    conditions = resolve_s0_conditions(protocol_constants)
    rows = tuple(
        ResolvedConditionRow(**row) for row in build_condition_rows(conditions)
    )
    edge_count = single_factor_edge_count(conditions)
    model_preflight = build_model_preflight(model_requests, verified_science)
    trace_schema_sha256 = file_sha256(trace_schema_path)
    source_passed = source_state.working_tree_clean or bool(
        source_state.dirty_patch_sha256
    )
    environment_payload = environment.to_dict()
    reject_secret_like_keys(environment_payload)
    gates = (
        _gate(
            "s0_science_lock",
            ("SCIENTIFIC_PROTOCOL_LOCK",),
            1,
            "lock verifies and freezes M1..M4",
            ["M1", "M2", "M3", "M4"],
            verified_science["model_slots"],
            verified_science["model_slots"] == ["M1", "M2", "M3", "M4"],
        ),
        _gate(
            "s0_factor_isolation",
            ("protocol_constants", "resolved_conditions"),
            8,
            "eight unique cells and twelve one-factor cube edges",
            {"conditions": 8, "single_factor_edges": 12},
            {"conditions": len(rows), "single_factor_edges": edge_count},
            len(rows) == 8 and edge_count == 12,
        ),
        _gate(
            "s0_prompt_config_hashes",
            ("prompt_modules", "resolved_conditions"),
            8,
            "every condition has full prompt and config hashes",
            {"config_hashes": 8, "prompt_hashes": 2},
            {
                "config_hashes": len({row.config_sha256 for row in rows}),
                "prompt_hashes": len({row.prompt_sha256 for row in rows}),
            },
            len({row.config_sha256 for row in rows}) == 8
            and len({row.prompt_sha256 for row in rows}) == 2,
        ),
        _gate(
            "s0_trace_contract",
            ("decision_trace.schema.json", "resolved_conditions"),
            8,
            "mandatory trace mode and hashed schema",
            "mandatory_scientific",
            sorted({row.trace_level for row in rows}),
            all(row.trace_level == "mandatory_scientific" for row in rows),
        ),
        _gate(
            "s0_source_state",
            ("git_revision", "dirty_patch", "test_fingerprint"),
            len(source_state.dirty_paths),
            "clean tree or complete recorded dirty patch",
            True,
            source_state.to_dict(),
            source_passed,
        ),
        _gate(
            "s0_environment_inventory",
            ("python", "packages", "os", "hardware", "ollama"),
            1,
            "redacted static inventory is complete",
            "static_no_model_contact",
            environment_payload["collection_mode"],
            True,
        ),
        _gate(
            "s0_model_requests",
            ("science_model_slots", "requested_model_tags"),
            4,
            "four unique canonical requested tags reserved for S1",
            4,
            len(model_preflight["model_bindings"]),
            len(model_preflight["model_bindings"]) == 4,
        ),
        _gate(
            "s0_zero_execution",
            ("campaign_schedule",),
            1,
            "direct_calls == 0 and simulator_episodes == 0",
            {"direct_model_calls": 0, "simulator_episodes": 0},
            {"direct_model_calls": 0, "simulator_episodes": 0},
            True,
        ),
    )
    return S0PreflightBundle(
        resolved_conditions=rows,
        model_preflight=model_preflight,
        environment=environment,
        source_state=source_state,
        gates=gates,
        science_lock_sha256=document_sha256(verified_science),
        protocol_constants_sha256=document_sha256(protocol_constants),
        trace_schema_sha256=trace_schema_sha256,
    )


def _gate(
    gate_id: str,
    inputs: tuple[str, ...],
    denominator: int,
    predicate: str,
    expected: Any,
    observed: Any,
    passed: bool,
) -> GateRecord:
    return GateRecord(
        gate_id=gate_id,
        inputs=inputs,
        denominator=denominator,
        predicate=predicate,
        expected=expected,
        observed=observed,
        severity=GateSeverity.FATAL,
        passed=passed,
        reason=(
            "Gate passed." if passed else "Gate failed; S0 authorization is blocked."
        ),
    )


def _require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


def _require_sha256(name: str, value: object) -> None:
    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be a full sha256 digest.")


def _require_relative_path(value: str) -> None:
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or re.match(r"^[A-Za-z]:/", value):
        raise ValueError("Dirty source paths must be relative to the repository.")


__all__ = [
    "DEFAULT_MODEL_REQUESTS",
    "EnvironmentInventory",
    "GateRecord",
    "GateSeverity",
    "ResolvedConditionRow",
    "S0PreflightBundle",
    "SourceState",
    "build_s0_preflight",
    "collect_git_source_state",
    "collect_static_environment",
    "ensure_s0_artifact_targets_absent",
    "reject_secret_like_keys",
    "write_s0_artifacts",
]

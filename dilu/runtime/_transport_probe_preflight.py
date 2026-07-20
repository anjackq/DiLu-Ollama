from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

from .protocol_locks import FINGERPRINT_FIELDS, document_sha256
from .scientific_transport_types import (
    CANONICAL_ACTION_TEXT_VALUES,
    SCHEMA_MECHANISM,
)
from .smoke_gates import reject_secret_like_keys

if TYPE_CHECKING:
    from .transport_probe import ModelProbeReport


_MODEL_SLOTS = ("M1", "M2", "M3", "M4")


def build_s1_preflight(
    *,
    s0_preflight: Mapping[str, Any],
    protocol_constants: Mapping[str, Any],
    reports: tuple["ModelProbeReport", ...],
    benchmark_sha256: str,
    environment_inventory: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _require_sha256("benchmark_sha256", benchmark_sha256)
    _validate_s0_preflight(s0_preflight)
    ordered = tuple(sorted(reports, key=lambda report: report.model.model_slot))
    if tuple(report.model.model_slot for report in ordered) != _MODEL_SLOTS:
        raise ValueError("S1 requires exactly one complete report for M1..M4.")
    _validate_reservations(s0_preflight, ordered)
    config = ordered[0].config.to_dict()
    if any(report.config.to_dict() != config for report in ordered[1:]):
        raise ValueError("S1 transport configuration drifted across models.")

    environment = (
        s0_preflight["environment_inventory"]
        if environment_inventory is None
        else environment_inventory
    )
    if not isinstance(environment, Mapping):
        raise ValueError("S1 environment inventory must be a mapping.")
    reject_secret_like_keys(environment)
    ollama = environment["ollama"]
    blocking_reasons = [
        reason for report in ordered for reason in report.blocking_reasons
    ]
    if ollama.get("status") != "provided_static" or not ollama.get("version"):
        blocking_reasons.append("environment:ollama_version")
    packages = environment.get("packages", {})
    for package in ("gymnasium", "highway-env"):
        if not isinstance(packages.get(package), str):
            blocking_reasons.append(f"environment:{package}")

    runtime_contract = _runtime_contract(
        protocol_constants=protocol_constants,
        reports=ordered,
        environment=environment,
    )
    rows = s0_preflight["resolved_conditions"]
    fingerprints = {
        "prompt_sha256": document_sha256(
            sorted({row["prompt_sha256"] for row in rows})
        ),
        "config_sha256": document_sha256(
            sorted({row["config_sha256"] for row in rows})
        ),
        "transport_sha256": document_sha256(runtime_contract),
        "benchmark_sha256": benchmark_sha256,
        "test_fingerprint_sha256": s0_preflight["source_state"][
            "test_fingerprint_sha256"
        ],
    }
    if set(fingerprints) != set(FINGERPRINT_FIELDS):
        raise ValueError("S1 fingerprint fields drifted.")
    preflight = {
        "artifact_type": "model_preflight_v1",
        "status": "passed" if not blocking_reasons else "blocked",
        "probe_count": sum(len(report.probes) for report in ordered),
        "model_bindings": [report.to_binding_dict() for report in ordered],
        "runtime_constants_sha256": document_sha256(protocol_constants),
        "trace_schema_sha256": s0_preflight["trace_schema_sha256"],
        "fingerprints": fingerprints,
        "runtime_contract": runtime_contract,
        "blocking_reasons": sorted(set(blocking_reasons)),
        "s0_preflight_sha256": document_sha256(s0_preflight),
    }
    reject_secret_like_keys(preflight)
    return preflight


def _validate_s0_preflight(preflight: Mapping[str, Any]) -> None:
    if preflight.get("artifact_type") != "s0_preflight_bundle_v1":
        raise ValueError("S1 requires the typed S0 preflight bundle.")
    if preflight.get("status") != "passed":
        raise ValueError("S1 requires passed S0 gates.")
    if preflight.get("model_calls") != 0 or preflight.get("simulator_episodes") != 0:
        raise ValueError("S0 execution counters drifted before S1.")
    if len(preflight.get("resolved_conditions", [])) != 8:
        raise ValueError("S1 requires all eight S0 conditions.")
    for field in ("trace_schema_sha256",):
        _require_sha256(field, preflight.get(field))


def _validate_reservations(
    s0_preflight: Mapping[str, Any],
    reports: tuple["ModelProbeReport", ...],
) -> None:
    reservations = s0_preflight["model_preflight"]["model_bindings"]
    expected = {
        item["model_slot"]: (item["family_label"], item["requested_tag"])
        for item in reservations
    }
    observed = {
        report.model.model_slot: (
            report.model.family_label,
            report.model.model_tag,
        )
        for report in reports
    }
    if expected != observed:
        raise ValueError("S1 model reports drifted from S0 reservations.")


def _runtime_contract(
    *,
    protocol_constants: Mapping[str, Any],
    reports: tuple["ModelProbeReport", ...],
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    fixed = protocol_constants.get("fixed_harness")
    if not isinstance(fixed, Mapping):
        raise ValueError("Protocol constants require fixed_harness.")
    config = reports[0].config
    contract = {
        "transport": {
            "profile": "ollama_native_chat",
            "native_endpoint": config.native_endpoint,
            "think_mode_by_model": {
                report.model.model_slot: config.think_mode.value for report in reports
            },
            "temperature": float(config.temperature),
            "context_tokens": config.context_tokens,
            "max_output_tokens": config.max_output_tokens,
            "timeout_sec": float(config.timeout_sec),
            "allow_transport_fallback": False,
            "adaptive_timeout": False,
        },
        "generation_seed": {
            "probe_seed": config.generation_seed,
            "main_master_seed": config.generation_seed,
            "rule": "primary_snapshot_or_post_divergence_sha256_uint32_v1",
        },
        "retry_policy": config.to_dict()["retry_policy"],
        "schema": {
            "mechanism": SCHEMA_MECHANISM,
            "canonical_values": list(CANONICAL_ACTION_TEXT_VALUES),
            "measurement_validator": fixed.get("parser_mode"),
        },
        "fallback_policy": fixed.get("fallback_policy"),
        "shield": fixed.get("shield"),
        "trace_level": fixed.get("trace_level"),
        "software_versions": {
            "python": environment["python"]["version"],
            "ollama": environment["ollama"]["version"],
            "packages": dict(environment["packages"]),
            "os": dict(environment["os"]),
        },
    }
    reject_secret_like_keys(contract)
    return contract


def _require_sha256(name: str, value: object) -> None:
    if (
        not isinstance(value, str)
        or not value.startswith("sha256:")
        or len(value) != 71
        or any(character not in "0123456789abcdef" for character in value[7:])
    ):
        raise ValueError(f"{name} must be a full sha256 digest.")


__all__ = ["build_s1_preflight"]

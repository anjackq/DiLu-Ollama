from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any
from urllib.parse import urlparse

from .harness_config import OutputEnforcement, RetryPolicy, ThinkMode
from .ollama_transport import OllamaModelIdentity
from .protocol_locks import document_sha256
from .scientific_transport_types import NativeGenerationOptions


class ProbeKind(str, Enum):
    HEALTH = "health"
    THINK_MODE = "think_mode"
    FREE_OUTPUT = "free_output"
    SCHEMA_OUTPUT = "schema_output"
    WARM_LATENCY = "warm_latency"


@dataclass(frozen=True)
class TransportProbeConfig:
    native_endpoint: str
    generation_seed: int
    temperature: float
    context_tokens: int
    max_output_tokens: int
    timeout_sec: float
    think_mode: ThinkMode
    retry_policy: RetryPolicy

    def __post_init__(self) -> None:
        parsed = urlparse(self.native_endpoint)
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("S1 native endpoint cannot contain credentials.")
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.path.rstrip("/") != "/api/chat"
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("S1 requires an absolute native /api/chat endpoint.")
        if (
            not isinstance(self.think_mode, ThinkMode)
            or self.think_mode is ThinkMode.AUTO
        ):
            raise ValueError("S1 think mode must be explicit.")
        if not isinstance(self.retry_policy, RetryPolicy):
            raise ValueError("S1 retry policy must be typed.")
        self.retry_policy.validate_scientific()
        self.options

    @property
    def options(self) -> NativeGenerationOptions:
        return NativeGenerationOptions(
            seed=self.generation_seed,
            temperature=self.temperature,
            num_ctx=self.context_tokens,
            num_predict=self.max_output_tokens,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "native_endpoint": self.native_endpoint,
            "generation_seed": self.generation_seed,
            "temperature": float(self.temperature),
            "context_tokens": self.context_tokens,
            "max_output_tokens": self.max_output_tokens,
            "timeout_sec": float(self.timeout_sec),
            "think_mode": self.think_mode.value,
            "retry_policy": {
                "max_transport_unavailable_retries": (
                    self.retry_policy.max_transport_unavailable_retries
                ),
                "retry_cooldown_sec": self.retry_policy.retry_cooldown_sec,
                "retry_on_timeout": self.retry_policy.retry_on_timeout,
                "retry_on_empty_output": self.retry_policy.retry_on_empty_output,
                "retry_on_schema_rejection": (
                    self.retry_policy.retry_on_schema_rejection
                ),
            },
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TransportProbeConfig":
        expected = {
            "native_endpoint",
            "generation_seed",
            "temperature",
            "context_tokens",
            "max_output_tokens",
            "timeout_sec",
            "think_mode",
            "retry_policy",
        }
        if set(value) != expected or not isinstance(value.get("retry_policy"), Mapping):
            raise ValueError("Transport probe config fields drifted.")
        retry = value["retry_policy"]
        return cls(
            native_endpoint=value["native_endpoint"],
            generation_seed=value["generation_seed"],
            temperature=value["temperature"],
            context_tokens=value["context_tokens"],
            max_output_tokens=value["max_output_tokens"],
            timeout_sec=value["timeout_sec"],
            think_mode=ThinkMode(value["think_mode"]),
            retry_policy=RetryPolicy(
                max_transport_unavailable_retries=retry[
                    "max_transport_unavailable_retries"
                ],
                retry_cooldown_sec=retry["retry_cooldown_sec"],
                retry_on_timeout=retry["retry_on_timeout"],
                retry_on_empty_output=retry["retry_on_empty_output"],
                retry_on_schema_rejection=retry["retry_on_schema_rejection"],
            ),
        )


@dataclass(frozen=True)
class ProbedModel:
    model_slot: str
    family_label: str
    model_tag: str
    model_digest: str

    def __post_init__(self) -> None:
        if self.model_slot not in {"M1", "M2", "M3", "M4"}:
            raise ValueError("Probe model slot must be M1..M4.")
        for name in ("family_label", "model_tag"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{name} must be canonical text.")
        OllamaModelIdentity(self.model_tag, self.model_digest)

    def to_dict(self) -> dict[str, str]:
        return {
            "model_slot": self.model_slot,
            "family_label": self.family_label,
            "model_tag": self.model_tag,
            "model_digest": self.model_digest,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ProbedModel":
        if set(value) != {
            "model_slot",
            "family_label",
            "model_tag",
            "model_digest",
        }:
            raise ValueError("Probed model fields drifted.")
        return cls(**value)


@dataclass(frozen=True)
class ProbeRecord:
    probe_id: str
    request_id: str
    probe_kind: ProbeKind
    model_slot: str
    model_tag: str
    model_digest: str
    native_endpoint: str
    options: NativeGenerationOptions
    output_enforcement: OutputEnforcement
    requested_think_mode: str
    effective_think_mode: str
    think_mode_verified: bool
    latency_class: str
    transport_success: bool
    generation_success: bool
    contract_success: bool
    stop_reason: str | None
    raw_output: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    first_token_latency_ms: float | None
    total_latency_ms: float
    identity_latency_ms: float
    generation_latency_ms: float
    backend_total_duration_ns: int | None
    attempt_ids: tuple[str, ...]
    error_class: str | None
    error_message: str | None

    @property
    def request_options(self) -> dict[str, int | float]:
        return self.options.to_payload()

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "request_id": self.request_id,
            "probe_kind": self.probe_kind.value,
            "model_slot": self.model_slot,
            "model_tag": self.model_tag,
            "model_digest": self.model_digest,
            "transport": "ollama_native_chat",
            "native_endpoint": self.native_endpoint,
            "request_options": self.request_options,
            "output_enforcement": self.output_enforcement.value,
            "requested_think_mode": self.requested_think_mode,
            "effective_think_mode": self.effective_think_mode,
            "think_mode_verified": self.think_mode_verified,
            "latency_class": self.latency_class,
            "transport_success": self.transport_success,
            "generation_success": self.generation_success,
            "contract_success": self.contract_success,
            "stop_reason": self.stop_reason,
            "raw_output": self.raw_output,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "first_token_latency_ms": self.first_token_latency_ms,
            "total_latency_ms": self.total_latency_ms,
            "identity_latency_ms": self.identity_latency_ms,
            "generation_latency_ms": self.generation_latency_ms,
            "backend_total_duration_ns": self.backend_total_duration_ns,
            "attempt_ids": list(self.attempt_ids),
            "error_class": self.error_class,
            "error_message": self.error_message,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ProbeRecord":
        expected = {
            "probe_id",
            "request_id",
            "probe_kind",
            "model_slot",
            "model_tag",
            "model_digest",
            "transport",
            "native_endpoint",
            "request_options",
            "output_enforcement",
            "requested_think_mode",
            "effective_think_mode",
            "think_mode_verified",
            "latency_class",
            "transport_success",
            "generation_success",
            "contract_success",
            "stop_reason",
            "raw_output",
            "prompt_tokens",
            "completion_tokens",
            "first_token_latency_ms",
            "total_latency_ms",
            "identity_latency_ms",
            "generation_latency_ms",
            "backend_total_duration_ns",
            "attempt_ids",
            "error_class",
            "error_message",
        }
        if set(value) != expected or value.get("transport") != "ollama_native_chat":
            raise ValueError("Transport probe record fields drifted.")
        options = value["request_options"]
        if not isinstance(options, Mapping) or set(options) != {
            "seed",
            "temperature",
            "num_ctx",
            "num_predict",
        }:
            raise ValueError("Transport probe request options drifted.")
        return cls(
            probe_id=value["probe_id"],
            request_id=value["request_id"],
            probe_kind=ProbeKind(value["probe_kind"]),
            model_slot=value["model_slot"],
            model_tag=value["model_tag"],
            model_digest=value["model_digest"],
            native_endpoint=value["native_endpoint"],
            options=NativeGenerationOptions(**options),
            output_enforcement=OutputEnforcement(value["output_enforcement"]),
            requested_think_mode=value["requested_think_mode"],
            effective_think_mode=value["effective_think_mode"],
            think_mode_verified=value["think_mode_verified"],
            latency_class=value["latency_class"],
            transport_success=value["transport_success"],
            generation_success=value["generation_success"],
            contract_success=value["contract_success"],
            stop_reason=value["stop_reason"],
            raw_output=value["raw_output"],
            prompt_tokens=value["prompt_tokens"],
            completion_tokens=value["completion_tokens"],
            first_token_latency_ms=value["first_token_latency_ms"],
            total_latency_ms=value["total_latency_ms"],
            identity_latency_ms=value["identity_latency_ms"],
            generation_latency_ms=value["generation_latency_ms"],
            backend_total_duration_ns=value["backend_total_duration_ns"],
            attempt_ids=tuple(value["attempt_ids"]),
            error_class=value["error_class"],
            error_message=value["error_message"],
        )


@dataclass(frozen=True)
class ModelProbeReport:
    model: ProbedModel
    config: TransportProbeConfig
    probes: tuple[ProbeRecord, ...]

    def __post_init__(self) -> None:
        if tuple(record.probe_kind for record in self.probes) != tuple(ProbeKind):
            raise ValueError("A model probe report requires the five canonical probes.")
        if any(
            record.model_slot != self.model.model_slot
            or record.model_tag != self.model.model_tag
            or record.model_digest != self.model.model_digest
            for record in self.probes
        ):
            raise ValueError("Probe records drifted from their model identity.")

    @property
    def passed(self) -> bool:
        return not self.blocking_reasons

    @property
    def blocking_reasons(self) -> tuple[str, ...]:
        reasons = []
        for record in self.probes:
            blocked = not record.transport_success or not record.generation_success
            if record.probe_kind is ProbeKind.SCHEMA_OUTPUT:
                blocked = blocked or not record.contract_success
            if record.probe_kind is ProbeKind.THINK_MODE:
                blocked = blocked or not record.think_mode_verified
            if record.probe_kind in {ProbeKind.HEALTH, ProbeKind.WARM_LATENCY}:
                blocked = blocked or not (record.raw_output or "").strip()
            if blocked:
                reasons.append(f"{self.model.model_slot}:{record.probe_kind.value}")
        return tuple(reasons)

    def by_kind(self, kind: ProbeKind) -> ProbeRecord:
        return next(record for record in self.probes if record.probe_kind is kind)

    def to_binding_dict(self) -> dict[str, Any]:
        evidence = {
            "model_slot": self.model.model_slot,
            "model_tag": self.model.model_tag,
            "model_digest": self.model.model_digest,
            "probes": [record.to_dict() for record in self.probes],
        }
        return {
            "model_slot": self.model.model_slot,
            "family_label": self.model.family_label,
            "requested_tag": self.model.model_tag,
            "model_tag": self.model.model_tag,
            "model_digest": self.model.model_digest,
            "probe_status": "passed" if self.passed else "blocked",
            "probe_count": len(self.probes),
            "capability_artifact_sha256": document_sha256(evidence),
            "probes": [record.to_dict() for record in self.probes],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_type": "model_probe_report_v1",
            "model": self.model.to_dict(),
            "config": self.config.to_dict(),
            "probes": [record.to_dict() for record in self.probes],
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "ModelProbeReport":
        if set(value) != {"artifact_type", "model", "config", "probes"}:
            raise ValueError("Model probe report fields drifted.")
        if value["artifact_type"] != "model_probe_report_v1":
            raise ValueError("Model probe report type drifted.")
        report = cls(
            model=ProbedModel.from_mapping(value["model"]),
            config=TransportProbeConfig.from_mapping(value["config"]),
            probes=tuple(ProbeRecord.from_mapping(item) for item in value["probes"]),
        )
        if report.to_dict() != dict(value):
            raise ValueError("Model probe report is not canonical.")
        return report


__all__ = [
    "ModelProbeReport",
    "ProbeKind",
    "ProbeRecord",
    "ProbedModel",
    "TransportProbeConfig",
]

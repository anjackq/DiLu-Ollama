from __future__ import annotations

from collections.abc import Callable, Mapping
import time
from typing import Any

from ._transport_probe_records import (
    ModelProbeReport,
    ProbeKind,
    ProbeRecord,
    ProbedModel,
    TransportProbeConfig,
)
from ._smoke_gate_resolution import S0_TRANSPORT_CANDIDATE
from .harness_config import OutputEnforcement, RetryPolicy, ThinkMode
from .ollama_scientific_client import OllamaScientificClient
from .ollama_transport import (
    OllamaModelIdentity,
    inspect_ollama_model_identity,
)
from .protocol_locks import document_sha256
from .scientific_transport_records import GenerationResult
from .scientific_transport_types import (
    CANONICAL_ACTION_TEXT_VALUES,
    SCHEMA_MECHANISM,
    GenerationRequest,
    ScientificTransportCapabilities,
)


def inspect_probe_model(
    *,
    model_slot: str,
    family_label: str,
    model_tag: str,
    config: TransportProbeConfig,
    identity_inspector: Callable[
        ..., OllamaModelIdentity
    ] = inspect_ollama_model_identity,
) -> ProbedModel:
    identity = identity_inspector(
        config.native_endpoint,
        model_tag,
        timeout_sec=min(config.timeout_sec, 10.0),
    )
    if not isinstance(identity, OllamaModelIdentity) or identity.model_tag != model_tag:
        raise ValueError("S1 identity inspection did not bind the exact requested tag.")
    return ProbedModel(
        model_slot=model_slot,
        family_label=family_label,
        model_tag=identity.model_tag,
        model_digest=identity.model_digest,
    )


def probe_config_from_protocol(
    protocol_constants: Mapping[str, Any],
    *,
    native_endpoint: str,
) -> TransportProbeConfig:
    fixed = protocol_constants.get("fixed_harness")
    if not isinstance(fixed, Mapping):
        raise ValueError("Protocol constants require fixed_harness.")
    retry = fixed.get("retry_policy")
    if not isinstance(retry, Mapping):
        raise ValueError("Protocol constants require a retry policy.")
    candidate = S0_TRANSPORT_CANDIDATE
    return TransportProbeConfig(
        native_endpoint=native_endpoint,
        generation_seed=candidate["generation_seed_master"],
        temperature=candidate["temperature"],
        context_tokens=candidate["context_tokens"],
        max_output_tokens=candidate["max_output_tokens"],
        timeout_sec=candidate["timeout_sec"],
        think_mode=ThinkMode(candidate["think_mode"]),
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


def run_model_transport_probes(
    *,
    model: ProbedModel,
    config: TransportProbeConfig,
    identity_inspector: Callable[
        ..., OllamaModelIdentity
    ] = inspect_ollama_model_identity,
    post: Callable[..., Any] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
    request_ids: Mapping[ProbeKind, str] | None = None,
) -> ModelProbeReport:
    resolved_ids = request_ids or {
        kind: f"s1-{model.model_slot.lower()}-{kind.value}" for kind in ProbeKind
    }
    if set(resolved_ids) != set(ProbeKind):
        raise ValueError("S1 request IDs must cover the five canonical probes.")
    records = tuple(
        _run_probe(
            model=model,
            config=config,
            probe_kind=probe_kind,
            identity_inspector=identity_inspector,
            post=post,
            sleep=sleep,
            clock=clock,
            request_id=resolved_ids[probe_kind],
        )
        for probe_kind in ProbeKind
    )
    return ModelProbeReport(model=model, config=config, probes=records)


def _run_probe(
    *,
    model: ProbedModel,
    config: TransportProbeConfig,
    probe_kind: ProbeKind,
    identity_inspector: Callable[..., OllamaModelIdentity],
    post: Callable[..., Any] | None,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
    request_id: str,
) -> ProbeRecord:
    capabilities = _candidate_capabilities(model, config)
    client_kwargs: dict[str, Any] = {
        "capabilities": capabilities,
        "retry_policy": config.retry_policy,
        "identity_inspector": identity_inspector,
        "sleep": sleep,
        "clock": clock,
    }
    if post is not None:
        client_kwargs["post"] = post
    client = OllamaScientificClient(**client_kwargs)
    output_enforcement = (
        OutputEnforcement.BACKEND_SCHEMA
        if probe_kind is ProbeKind.SCHEMA_OUTPUT
        else OutputEnforcement.PROMPT_ONLY
    )
    request = GenerationRequest(
        model_tag=model.model_tag,
        model_digest=model.model_digest,
        request_id=request_id,
        messages=_probe_messages(probe_kind),
        native_endpoint=config.native_endpoint,
        options=config.options,
        output_enforcement=output_enforcement,
        think_mode=config.think_mode,
        timeout_sec=config.timeout_sec,
    )
    result = client.generate(request)
    return _record_from_result(model, probe_kind, result)


def _candidate_capabilities(
    model: ProbedModel,
    config: TransportProbeConfig,
) -> ScientificTransportCapabilities:
    candidate = {
        "model_slot": model.model_slot,
        "model_tag": model.model_tag,
        "model_digest": model.model_digest,
        "transport": config.to_dict(),
        "schema_mechanism": SCHEMA_MECHANISM,
    }
    return ScientificTransportCapabilities(
        model_tag=model.model_tag,
        model_digest=model.model_digest,
        native_endpoint=config.native_endpoint,
        supported_think_modes=(config.think_mode,),
        seed_verified=True,
        schema_verified=True,
        capability_probe_id=f"s1-{model.model_slot.lower()}-native-probe",
        capability_artifact_hash=document_sha256(candidate),
        schema_mechanism=SCHEMA_MECHANISM,
    )


def _probe_messages(probe_kind: ProbeKind) -> tuple[tuple[str, str], ...]:
    system = (
        "Transport probe only. Return the canonical action line "
        "Response to user:#### 1 and no explanation."
    )
    user = "Select action 1 (IDLE) for this deterministic transport check."
    if probe_kind is ProbeKind.FREE_OUTPUT:
        user = "State which action you choose for IDLE."
    return (("system", system), ("user", user))


def _record_from_result(
    model: ProbedModel,
    probe_kind: ProbeKind,
    result: GenerationResult,
) -> ProbeRecord:
    timing = result.backend_timing
    think_verified = result.transport_succeeded and (
        result.think_mode is not ThinkMode.NO_THINK
        or not result.thinking_response.strip()
    )
    return ProbeRecord(
        probe_id=f"s1-{model.model_slot.lower()}-{probe_kind.value}",
        request_id=result.request_id,
        probe_kind=probe_kind,
        model_slot=model.model_slot,
        model_tag=result.model_tag,
        model_digest=result.model_digest,
        native_endpoint=result.native_endpoint,
        options=result.options,
        output_enforcement=result.output_enforcement,
        requested_think_mode=result.think_mode.value,
        effective_think_mode=result.think_mode.value,
        think_mode_verified=think_verified,
        latency_class=_latency_class(probe_kind),
        transport_success=result.transport_succeeded,
        generation_success=result.succeeded,
        contract_success=result.contract_text in CANONICAL_ACTION_TEXT_VALUES,
        stop_reason=result.stop_reason,
        raw_output=result.raw_response,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        first_token_latency_ms=None,
        total_latency_ms=result.latency_ms,
        identity_latency_ms=result.identity_latency_ms,
        generation_latency_ms=result.generation_latency_ms,
        backend_total_duration_ns=(
            None if timing is None else timing.total_duration_ns
        ),
        attempt_ids=result.attempt_ids,
        error_class=(None if result.error_class is None else result.error_class.value),
        error_message=result.error_message,
    )


def _latency_class(probe_kind: ProbeKind) -> str:
    if probe_kind is ProbeKind.HEALTH:
        return "cold"
    if probe_kind is ProbeKind.WARM_LATENCY:
        return "warm"
    return "steady"


def build_s1_preflight(**kwargs: Any) -> dict[str, Any]:
    from ._transport_probe_preflight import build_s1_preflight as implementation

    return implementation(**kwargs)


def write_s1_artifacts(**kwargs: Any) -> dict[str, Any]:
    from ._transport_probe_artifacts import write_s1_artifacts as implementation

    return implementation(**kwargs)


__all__ = [
    "ModelProbeReport",
    "ProbeKind",
    "ProbeRecord",
    "ProbedModel",
    "TransportProbeConfig",
    "build_s1_preflight",
    "inspect_probe_model",
    "probe_config_from_protocol",
    "run_model_transport_probes",
    "write_s1_artifacts",
]

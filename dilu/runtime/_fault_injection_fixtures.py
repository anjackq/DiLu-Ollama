from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import requests

from .action_resolution import resolve_action
from .fault_injection import FaultInjectionRecord
from .harness_config import (
    ExecutionMode,
    OutputEnforcement,
    RetryPolicy,
    ShieldConfig,
    ThinkMode,
)
from .ollama_scientific_client import OllamaScientificClient
from .ollama_transport import OllamaModelIdentity
from .runtime_failures import RuntimeFailureClass
from .scientific_trace import ScientificTraceWriteError
from .scientific_transport_records import GenerationResult
from .scientific_transport_types import (
    GenerationRequest,
    NativeGenerationOptions,
    ScientificTransportCapabilities,
)
from .shield_stack import execute_shield_stack


_MODEL_TAG = "qwen3:0.6b"
_MODEL_DIGEST = "sha256:" + "a" * 64
_ENDPOINT = "http://localhost:11434/api/chat"


def build_fault_injection_records() -> tuple[FaultInjectionRecord, ...]:
    return (
        _action_fixture(
            "strict_valid_action",
            "Response to user:#### 3",
            (0, 1, 2, 3, 4),
            "ready_action_3",
        ),
        _recoverable_fixture(),
        _action_fixture(
            "invalid_response_fallback",
            "choose the left lane",
            (0, 1, 2, 3, 4),
            "fallback_syntax_invalid",
        ),
        _action_fixture(
            "empty_response_fallback",
            "",
            (0, 1, 2, 3, 4),
            "fallback_model_empty_output",
        ),
        _action_fixture(
            "generation_timeout_fallback",
            "",
            (0, 1, 2, 3, 4),
            "fallback_generation_timeout",
            timed_out=True,
        ),
        _action_fixture(
            "unavailable_action_fallback",
            "Response to user:#### 3",
            (1, 4),
            "fallback_action_unavailable",
        ),
        _action_fixture(
            "fixed_idle_fallback",
            "Action id: 4",
            (0, 1, 2, 3, 4),
            "fallback_fixed_idle",
            fixed_idle_focus=True,
        ),
        _shield_fixture("lane_shield_override"),
        _shield_fixture("longitudinal_shield_override"),
        _shield_fixture("flow_shield_override"),
        _transport_drift_fixture(),
        _trace_failure_fixture(),
    )


def _action_fixture(
    branch_id: str,
    raw_response: str,
    available_actions: tuple[int, ...],
    expected_outcome: str,
    *,
    timed_out: bool = False,
    fixed_idle_focus: bool = False,
) -> FaultInjectionRecord:
    generation = _generate(branch_id, raw_response, timed_out=timed_out)
    parser_input = generation.contract_text or generation.raw_response or ""
    resolution = resolve_action(
        parser_input,
        available_action_ids=available_actions,
        timed_out=generation.error_class is RuntimeFailureClass.GENERATION_TIMEOUT,
    )
    if resolution.violation is None:
        observed_outcome = f"ready_action_{resolution.final_resolved_action}"
    elif fixed_idle_focus:
        observed_outcome = (
            "fallback_fixed_idle"
            if resolution.fallback_action == resolution.final_resolved_action == 1
            else "fallback_not_fixed_idle"
        )
    else:
        observed_outcome = f"fallback_{resolution.violation.value}"
    error = generation.error_class or resolution.violation
    return FaultInjectionRecord(
        branch_id=branch_id,
        component="action_resolution",
        expected_outcome=expected_outcome,
        observed_outcome=observed_outcome,
        error_class=None if error is None else error.value,
        attempt_ids=generation.attempt_ids,
        syntax_status=resolution.syntax_status.value,
        action_available=resolution.action_available.value,
        fallback_action_id=resolution.fallback_action,
        final_action_id=resolution.final_resolved_action,
    )


def _recoverable_fixture() -> FaultInjectionRecord:
    raw_response = "3"
    if not raw_response.isdigit() or int(raw_response) not in range(5):
        raise ValueError("Recoverable fixture must expose one candidate action ID.")
    return _action_fixture(
        "recoverable_rejected_strict",
        raw_response,
        (0, 1, 2, 3, 4),
        "fallback_syntax_invalid",
    )


def _generate(
    branch_id: str,
    raw_response: str,
    *,
    timed_out: bool,
) -> GenerationResult:
    def post(*_: Any, **__: Any) -> _FakeResponse:
        if timed_out:
            raise requests.Timeout("injected generation timeout")
        return _FakeResponse(_success_payload(raw_response))

    return _client(post=post).generate(_request(branch_id))


def _transport_drift_fixture() -> FaultInjectionRecord:
    def forbidden(*_: Any, **__: Any) -> Any:
        raise AssertionError("Transport drift must block before identity or POST.")

    request = _request(
        "transport_profile_drift",
        endpoint="http://localhost:11435/api/chat",
    )
    result = _client(post=forbidden, identity_inspector=forbidden).generate(request)
    observed = (
        "blocked_before_attempt"
        if result.requires_cell_abort and not result.attempts
        else "transport_drift_not_fail_fast"
    )
    return FaultInjectionRecord(
        branch_id="transport_profile_drift",
        component="transport",
        expected_outcome="blocked_before_attempt",
        observed_outcome=observed,
        error_class=None if result.error_class is None else result.error_class.value,
        attempt_ids=result.attempt_ids,
        fail_fast=True,
    )


def _shield_fixture(branch_id: str) -> FaultInjectionRecord:
    scenario, proposed_action, expected_stage, expected_action = _shield_case(branch_id)
    stack = execute_shield_stack(
        scenario=scenario,
        proposed_action_id=proposed_action,
        fallback_modified_action_id=proposed_action,
        execution_mode=ExecutionMode.SHIELDED,
        shield_config=ShieldConfig.implementation_defaults(),
    )
    applied = tuple(stage for stage in stack.stages if stage.applied)
    observed_stage = applied[0].stage_name if len(applied) == 1 else None
    observed = (
        f"override:{observed_stage}:{proposed_action}->{stack.executed_action_id}"
    )
    expected = f"override:{expected_stage}:{proposed_action}->{expected_action}"
    return FaultInjectionRecord(
        branch_id=branch_id,
        component="shield_stack",
        expected_outcome=expected,
        observed_outcome=observed,
        final_action_id=stack.executed_action_id,
        shield_stage_order=tuple(stage.stage_name for stage in stack.stages),
        applied_shield_stage=observed_stage,
        shield_reason=None if not applied else applied[0].reason,
    )


def _shield_case(branch_id: str) -> tuple["_Scenario", int, str, int]:
    if branch_id == "lane_shield_override":
        ego = _Vehicle(lane_rank=1, x=0.0, speed=20.0)
        target_front = _Vehicle(lane_rank=0, x=5.0, speed=20.0)
        return _Scenario(ego, (ego, target_front)), 0, "lane_change", 1
    if branch_id == "longitudinal_shield_override":
        ego = _Vehicle(lane_rank=1, x=0.0, speed=25.0)
        front = _Vehicle(lane_rank=1, x=5.0, speed=0.0)
        return _Scenario(ego, (ego, front)), 3, "longitudinal_safety", 4
    if branch_id == "flow_shield_override":
        ego = _Vehicle(lane_rank=1, x=0.0, speed=5.0)
        return _Scenario(ego, (ego,)), 1, "low_speed_recovery", 3
    raise ValueError(f"Unknown shield fault branch: {branch_id}")


def _trace_failure_fixture() -> FaultInjectionRecord:
    try:
        _FailingTraceSink().append(object())
    except ScientificTraceWriteError as error:
        observed = "raised_before_execution"
        error_class = error.failure_class.value
    else:
        observed = "write_failure_not_raised"
        error_class = None
    return FaultInjectionRecord(
        branch_id="trace_write_failure",
        component="trace_writer",
        expected_outcome="raised_before_execution",
        observed_outcome=observed,
        error_class=error_class,
        fail_fast=True,
    )


def _client(
    *,
    post: Callable[..., Any],
    identity_inspector: Callable[..., Any] | None = None,
) -> OllamaScientificClient:
    return OllamaScientificClient(
        capabilities=_capabilities(),
        retry_policy=RetryPolicy(
            max_transport_unavailable_retries=1,
            retry_cooldown_sec=10.0,
            retry_on_timeout=False,
            retry_on_empty_output=False,
            retry_on_schema_rejection=False,
        ),
        identity_inspector=identity_inspector or _identity_inspector,
        post=post,
        sleep=lambda _seconds: None,
        clock=lambda: 0.0,
    )


def _request(branch_id: str, *, endpoint: str = _ENDPOINT) -> GenerationRequest:
    return GenerationRequest(
        model_tag=_MODEL_TAG,
        model_digest=_MODEL_DIGEST,
        request_id=f"s1f-{branch_id}",
        messages=(("system", "fault fixture"), ("user", "select one action")),
        native_endpoint=endpoint,
        options=NativeGenerationOptions(
            seed=20270713,
            temperature=0.0,
            num_ctx=4096,
            num_predict=64,
        ),
        output_enforcement=OutputEnforcement.PROMPT_ONLY,
        think_mode=ThinkMode.NO_THINK,
        timeout_sec=60.0,
    )


def _capabilities() -> ScientificTransportCapabilities:
    return ScientificTransportCapabilities(
        model_tag=_MODEL_TAG,
        model_digest=_MODEL_DIGEST,
        native_endpoint=_ENDPOINT,
        supported_think_modes=(ThinkMode.NO_THINK,),
        seed_verified=True,
        schema_verified=True,
        capability_probe_id="s1f-deterministic-fixture",
        capability_artifact_hash="sha256:" + "c" * 64,
        schema_mechanism="ollama_api_chat_json_string_enum_v1",
    )


def _identity_inspector(
    _api_base: str,
    model_tag: str,
    *,
    timeout_sec: float,
) -> OllamaModelIdentity:
    del timeout_sec
    return OllamaModelIdentity(model_tag=model_tag, model_digest=_MODEL_DIGEST)


def _success_payload(content: str) -> dict[str, Any]:
    return {
        "model": _MODEL_TAG,
        "message": {"role": "assistant", "content": content, "thinking": ""},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 19,
        "eval_count": 0 if not content else 7,
        "total_duration": 120_000_000,
        "load_duration": 10_000_000,
        "prompt_eval_duration": 40_000_000,
        "eval_duration": 60_000_000,
    }


class _FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.status_code = 200
        self.text = json.dumps(payload)
        self.history: tuple[object, ...] = ()

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._payload


@dataclass(frozen=True)
class _Vehicle:
    lane_rank: int
    x: float
    speed: float

    @property
    def lane_index(self) -> tuple[str, str, int]:
        return "a", "b", self.lane_rank

    @property
    def position(self) -> tuple[float, float]:
        return self.x, 0.0


class _Scenario:
    def __init__(self, ego: _Vehicle, vehicles: tuple[_Vehicle, ...]) -> None:
        self.ego = ego
        self.road = SimpleNamespace(vehicles=vehicles)

    def scenario_family(self) -> str:
        return "highway"

    def available_action_ids(self) -> tuple[int, ...]:
        return 0, 1, 2, 3, 4

    def preferred_fallback_action_id(self) -> int:
        return 1


class _FailingTraceSink:
    def append(self, _record: object) -> None:
        raise ScientificTraceWriteError("injected trace write failure")


__all__ = ["build_fault_injection_records"]

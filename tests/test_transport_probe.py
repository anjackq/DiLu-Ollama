from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import requests
import yaml
from jsonschema import validate

from dilu.runtime.harness_config import RetryPolicy, ThinkMode
from dilu.runtime.ollama_transport import OllamaModelIdentity
from dilu.runtime.protocol_locks import (
    build_runtime_protocol_lock,
    build_scientific_protocol_lock,
    verify_lock_document,
)
from dilu.runtime.smoke_gates import (
    DEFAULT_MODEL_REQUESTS,
    EnvironmentInventory,
    SourceState,
    build_s0_preflight,
)
from dilu.runtime.transport_probe import (
    ProbeKind,
    TransportProbeConfig,
    build_s1_preflight,
    inspect_probe_model,
    run_model_transport_probes,
)


ROOT = Path(__file__).resolve().parents[1]
SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64


class FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.text = json.dumps(payload)
        self.history: list[object] = []

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            error = requests.HTTPError(f"status={self.status_code}")
            error.response = self
            raise error

    def json(self) -> dict[str, Any]:
        return self._payload


def _probe_config() -> TransportProbeConfig:
    return TransportProbeConfig(
        native_endpoint="http://localhost:11434/api/chat",
        generation_seed=20270713,
        temperature=0.0,
        context_tokens=4096,
        max_output_tokens=64,
        timeout_sec=60.0,
        think_mode=ThinkMode.NO_THINK,
        retry_policy=RetryPolicy(
            max_transport_unavailable_retries=1,
            retry_cooldown_sec=10.0,
            retry_on_timeout=False,
            retry_on_empty_output=False,
            retry_on_schema_rejection=False,
        ),
    )


def _success_payload(model_tag: str, content: str) -> dict[str, Any]:
    return {
        "model": model_tag,
        "message": {"role": "assistant", "content": content, "thinking": ""},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 17,
        "eval_count": 6,
        "total_duration": 120_000_000,
        "load_duration": 10_000_000,
        "prompt_eval_duration": 40_000_000,
        "eval_duration": 60_000_000,
    }


def _run_report(
    *,
    slot: str = "M1",
    family: str = "Qwen 0.6B",
    tag: str = "qwen3:0.6b",
    digest: str = SHA_A,
    schema_invalid: bool = False,
):
    now = [0.0]
    payloads: list[dict[str, Any]] = []
    durations = [0.050, 0.020, 0.020, 0.020, 0.010]

    def clock() -> float:
        return now[0]

    def inspect_identity(
        api_base: str,
        model_tag: str,
        *,
        timeout_sec: float,
    ) -> OllamaModelIdentity:
        del api_base, timeout_sec
        now[0] += 0.001
        return OllamaModelIdentity(model_tag=model_tag, model_digest=digest)

    def post(*args: Any, **kwargs: Any) -> FakeResponse:
        del args
        index = len(payloads)
        request_payload = kwargs["json"]
        payloads.append(request_payload)
        now[0] += durations[index]
        if index == 2:
            content = "I would use action 1."
        elif index == 3:
            content = "not-json" if schema_invalid else '"Response to user:#### 1"'
        else:
            content = "Response to user:#### 1"
        return FakeResponse(_success_payload(tag, content))

    config = _probe_config()
    model = inspect_probe_model(
        model_slot=slot,
        family_label=family,
        model_tag=tag,
        config=config,
        identity_inspector=inspect_identity,
    )
    report = run_model_transport_probes(
        model=model,
        config=config,
        identity_inspector=inspect_identity,
        post=post,
        clock=clock,
        sleep=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    return report, payloads


def _science_lock() -> dict[str, object]:
    spec = yaml.safe_load(
        (ROOT / "protocol" / "iclr2027" / "stress_v3_science.yaml").read_text(
            encoding="utf-8"
        )
    )
    return build_scientific_protocol_lock(spec=spec, sensitivity_sha256=SHA_A)


def _protocol_constants() -> dict[str, object]:
    return yaml.safe_load(
        (ROOT / "configs" / "iclr2027" / "protocol_constants.yaml").read_text(
            encoding="utf-8"
        )
    )


def _s0_bundle():
    source = SourceState(
        revision="a" * 40,
        dirty_paths=(),
        dirty_patch_sha256=None,
        code_fingerprint_sha256=SHA_A,
        test_fingerprint_sha256=SHA_B,
    )
    environment = EnvironmentInventory(
        python_version="3.12.0",
        python_implementation="CPython",
        os_name="Windows",
        os_release="11",
        machine="AMD64",
        processor="x86_64",
        physical_cpu_count=8,
        logical_cpu_count=16,
        memory_total_bytes=32 * 1024**3,
        packages=(
            ("gymnasium", "1.1.1"),
            ("highway-env", "1.10.2"),
            ("requests", "2.32.3"),
        ),
        ollama_version="0.11.10",
        ollama_status="provided_static",
    )
    return build_s0_preflight(
        science_lock=_science_lock(),
        protocol_constants=_protocol_constants(),
        model_requests=DEFAULT_MODEL_REQUESTS,
        source_state=source,
        environment=environment,
        trace_schema_path=ROOT / "schemas" / "iclr2027" / "decision_trace.schema.json",
    )


def _s0_preflight() -> dict[str, Any]:
    return _s0_bundle().to_dict()


def _panel_reports(*, blocked_slot: str | None = None):
    reports = []
    panel = (
        ("M1", "Qwen 0.6B", "qwen3:0.6b", "a"),
        ("M2", "Llama 1B", "llama3.2:1b", "b"),
        ("M3", "Llama 3B", "llama3.2:3b", "c"),
        ("M4", "Qwen 8B", "qwen3:8b", "d"),
    )
    for slot, family, tag, digest_character in panel:
        report, _ = _run_report(
            slot=slot,
            family=family,
            tag=tag,
            digest="sha256:" + digest_character * 64,
            schema_invalid=slot == blocked_slot,
        )
        reports.append(report)
    return tuple(reports)


def test_five_native_probes_capture_complete_transport_evidence() -> None:
    report, payloads = _run_report()

    assert report.passed
    assert [record.probe_kind for record in report.probes] == list(ProbeKind)
    assert len(payloads) == 5
    assert all(record.model_tag == "qwen3:0.6b" for record in report.probes)
    assert all(record.model_digest == SHA_A for record in report.probes)
    assert [record.request_id for record in report.probes] == [
        f"s1-m1-{probe_kind.value}" for probe_kind in ProbeKind
    ]
    assert all(
        record.native_endpoint == "http://localhost:11434/api/chat"
        for record in report.probes
    )
    assert all(record.request_options["seed"] == 20270713 for record in report.probes)
    assert all(record.effective_think_mode == "no_think" for record in report.probes)
    assert all(record.stop_reason == "stop" for record in report.probes)
    assert all(record.prompt_tokens == 17 for record in report.probes)
    assert all(record.completion_tokens == 6 for record in report.probes)
    assert all(record.first_token_latency_ms is None for record in report.probes)
    assert all(record.error_class is None for record in report.probes)

    free = report.by_kind(ProbeKind.FREE_OUTPUT)
    assert free.transport_success
    assert free.generation_success
    assert not free.contract_success
    assert free.raw_output == "I would use action 1."
    schema = report.by_kind(ProbeKind.SCHEMA_OUTPUT)
    assert schema.transport_success
    assert schema.contract_success
    assert schema.raw_output == '"Response to user:#### 1"'
    assert "format" not in payloads[2]
    assert "format" in payloads[3]
    assert (
        report.by_kind(ProbeKind.WARM_LATENCY).total_latency_ms
        < report.by_kind(ProbeKind.HEALTH).total_latency_ms
    )


def test_schema_contract_failure_blocks_suite_without_transport_downgrade() -> None:
    report, payloads = _run_report(schema_invalid=True)

    schema = report.by_kind(ProbeKind.SCHEMA_OUTPUT)
    assert schema.transport_success
    assert not schema.generation_success
    assert not schema.contract_success
    assert schema.error_class == "schema_rejection"
    assert not report.passed
    assert len(payloads) == 5
    assert "format" in payloads[3]
    assert all(payload["model"] == "qwen3:0.6b" for payload in payloads)


def test_four_complete_reports_build_passed_preflight_and_runtime_lock() -> None:
    preflight = build_s1_preflight(
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        reports=_panel_reports(),
        benchmark_sha256=SHA_A,
    )
    runtime_lock = build_runtime_protocol_lock(
        science_lock=_science_lock(),
        preflight=preflight,
    )

    assert preflight["status"] == "passed"
    assert preflight["probe_count"] == 20
    assert [item["probe_count"] for item in preflight["model_bindings"]] == [
        5,
        5,
        5,
        5,
    ]
    assert preflight["runtime_contract"]["transport"]["profile"] == (
        "ollama_native_chat"
    )
    assert preflight["runtime_contract"]["transport"]["native_endpoint"] == (
        "http://localhost:11434/api/chat"
    )
    assert preflight["runtime_contract"]["schema"]["mechanism"] == (
        "ollama_api_chat_json_string_enum_v1"
    )
    assert preflight["runtime_contract"]["software_versions"]["ollama"] == ("0.11.10")
    verify_lock_document(runtime_lock)
    schema = json.loads(
        (ROOT / "schemas" / "iclr2027" / "smoke_artifacts.schema.json").read_text(
            encoding="utf-8"
        )
    )
    validate(instance=preflight, schema=schema)


def test_s1_preflight_uses_live_environment_instead_of_stale_s0_inventory() -> None:
    s0_preflight = _s0_preflight()
    s0_preflight["environment_inventory"]["ollama"] = {
        "version": None,
        "status": "deferred_to_s1",
    }
    live_environment = _s0_preflight()["environment_inventory"]

    preflight = build_s1_preflight(
        s0_preflight=s0_preflight,
        protocol_constants=_protocol_constants(),
        reports=_panel_reports(),
        benchmark_sha256=SHA_A,
        environment_inventory=live_environment,
    )

    assert preflight["status"] == "passed"
    assert preflight["runtime_contract"]["software_versions"]["ollama"] == ("0.11.10")


def test_blocked_model_preflight_cannot_generate_runtime_lock() -> None:
    preflight = build_s1_preflight(
        s0_preflight=_s0_preflight(),
        protocol_constants=_protocol_constants(),
        reports=_panel_reports(blocked_slot="M1"),
        benchmark_sha256=SHA_A,
    )

    assert preflight["status"] == "blocked"
    assert "M1:schema_output" in preflight["blocking_reasons"]
    with pytest.raises(ValueError, match="passed S1 preflight"):
        build_runtime_protocol_lock(
            science_lock=_science_lock(),
            preflight=preflight,
        )

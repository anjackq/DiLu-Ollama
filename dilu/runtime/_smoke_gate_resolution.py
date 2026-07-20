from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from dilu.driver_agent.prompt_modules import build_prompt_artifact

from .harness_config import HarnessConfig, diff_conditions, resolve_main_conditions


DEFAULT_MODEL_REQUESTS = {
    "M1": "qwen3:0.6b",
    "M2": "llama3.2:1b",
    "M3": "llama3.2:3b",
    "M4": "qwen3:8b",
}
S0_TRANSPORT_CANDIDATE = {
    "profile": "ollama_native_chat",
    "think_mode": "no_think",
    "temperature": 0.0,
    "context_tokens": 4096,
    "max_output_tokens": 64,
    "timeout_sec": 60.0,
    "generation_seed_master": 20270713,
    "allow_transport_fallback": False,
    "adaptive_timeout": False,
}


@dataclass(frozen=True)
class ResolvedConditionRow:
    condition_id: str
    policy_content: str
    output_enforcement: str
    execution_mode: str
    config_sha256: str
    prompt_sha256: str
    parser_mode: str
    resolver_mode: str
    fallback_policy: str
    trace_level: str

    def to_dict(self) -> dict[str, str]:
        return self.__dict__.copy()


def resolve_s0_conditions(
    protocol_constants: Mapping[str, Any],
) -> tuple[HarnessConfig, ...]:
    if protocol_constants.get("status") != "pre_runtime_lock_template":
        raise ValueError("Protocol constants must be the pre-runtime-lock template.")
    fixed = protocol_constants.get("fixed_harness")
    if not isinstance(fixed, Mapping):
        raise ValueError("Protocol constants require fixed_harness.")
    mapping = {
        "condition": {
            "policy_content": "historical_dilu_2024",
            "output_enforcement": "prompt_only",
            "execution_mode": "unshielded_operational",
        },
        "parser_mode": fixed.get("parser_mode"),
        "resolver_mode": fixed.get("resolver_mode"),
        "fallback_policy": fixed.get("fallback_policy"),
        "shield": fixed.get("shield"),
        "transport": S0_TRANSPORT_CANDIDATE,
        "retry_policy": fixed.get("retry_policy"),
        "trace_level": fixed.get("trace_level"),
    }
    config = HarnessConfig.from_mapping(mapping)
    config.validate_scientific()
    return resolve_main_conditions(config)


def build_condition_rows(
    conditions: tuple[HarnessConfig, ...],
) -> tuple[dict[str, str], ...]:
    rows = []
    for condition in conditions:
        prompt = build_prompt_artifact(
            condition.condition.policy_content,
            output_enforcement=condition.condition.output_enforcement,
            few_shot_num=0,
        )
        rows.append(
            {
                "condition_id": condition.condition_id(),
                "policy_content": condition.condition.policy_content.value,
                "output_enforcement": condition.condition.output_enforcement.value,
                "execution_mode": condition.condition.execution_mode.value,
                "config_sha256": "sha256:" + condition.config_hash(),
                "prompt_sha256": "sha256:" + prompt.prompt_hash(),
                "parser_mode": condition.parser_mode.value,
                "resolver_mode": condition.resolver_mode.value,
                "fallback_policy": condition.fallback_policy.value,
                "trace_level": condition.trace_level.value,
            }
        )
    return tuple(rows)


def single_factor_edge_count(conditions: tuple[HarnessConfig, ...]) -> int:
    edges = 0
    for index, left in enumerate(conditions):
        for right in conditions[index + 1 :]:
            differences = diff_conditions(left, right)
            if len(differences) == 1 and next(iter(differences)).startswith(
                "condition."
            ):
                edges += 1
    return edges


def build_model_preflight(
    requests: Mapping[str, str], science_lock: Mapping[str, Any]
) -> dict[str, Any]:
    slots = science_lock["model_slots"]
    if set(requests) != set(slots):
        raise ValueError("Model requests must resolve exactly M1..M4.")
    tags = []
    bindings = []
    panel = {
        item["model_slot"]: item["family_label"]
        for item in science_lock["science"]["provisional_model_panel"]
    }
    for slot in slots:
        tag = requests[slot]
        if not isinstance(tag, str) or not tag or tag != tag.strip() or ":" not in tag:
            raise ValueError(f"{slot} requires a canonical model tag.")
        if tag.lower().endswith(":latest"):
            raise ValueError(f"{slot} uses a mutable model alias.")
        tags.append(tag)
        bindings.append(
            {
                "model_slot": slot,
                "family_label": panel[slot],
                "requested_tag": tag,
                "model_digest": None,
                "probe_status": "reserved_for_s1",
                "probes": [],
            }
        )
    if len(tags) != len(set(tags)):
        raise ValueError("Requested model tags must be unique.")
    return {
        "artifact_type": "model_preflight_v1",
        "status": "reserved_s0",
        "probe_count": 0,
        "model_bindings": bindings,
    }


__all__ = [
    "DEFAULT_MODEL_REQUESTS",
    "ResolvedConditionRow",
    "build_condition_rows",
    "build_model_preflight",
    "resolve_s0_conditions",
    "single_factor_edge_count",
]

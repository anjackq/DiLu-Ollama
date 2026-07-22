"""Public runtime API with dependency-isolated lazy exports."""

from __future__ import annotations

import importlib
from types import MappingProxyType


_EXPORT_GROUPS = (
    (
        ".llm_env",
        (
            "configure_runtime_env",
            "openai_compatible_default_headers_from_env",
            "openai_compatible_default_headers_from_config",
        ),
    ),
    (".config_loader", ("load_runtime_config",)),
    (
        ".ollama_transport",
        (
            "OllamaNativeChatResolution",
            "normalize_ollama_native_chat_mode",
            "normalize_ollama_think_mode",
            "ollama_model_maybe_supports_thinking",
            "resolve_ollama_native_chat_mode",
        ),
    ),
    (
        ".token_usage",
        (
            "aggregate_episode_token_usage",
            "combine_token_usage_records",
            "build_token_usage_record_from_langchain_message",
            "build_token_usage_record_from_ollama_native_payload",
            "build_whitespace_estimate_token_usage",
        ),
    ),
    (
        ".highway_env_config",
        (
            "build_highway_env_config",
            "resolve_simulation_env_mode",
            "build_native_highway_env_config",
            "resolve_simulation_env_bundle",
        ),
    ),
    (
        ".highway_scenario_spec",
        (
            "apply_highway_scenario_spec",
            "normalize_scenario_spec",
            "scenario_spec_summary",
        ),
    ),
    (".constants", ("DEFAULT_DILU_SEEDS",)),
    (
        ".task_benchmark",
        (
            "DEFAULT_BENCHMARK_CASE_SET",
            "load_benchmark_case_set",
            "build_benchmark_case_set_fingerprint",
            "build_case_env_config",
            "benchmark_max_steps",
            "build_benchmark_instruction",
            "benchmark_metric_config",
            "validate_benchmark_case_set",
            "summarize_benchmark_episodes",
            "benchmark_result_validity",
            "BenchmarkEpisodeEvaluator",
            "augment_behavior_aware_benchmark_episode",
        ),
    ),
    (
        ".model_policy",
        (
            "resolve_model_policy",
            "apply_model_policy_to_env",
            "build_decision_timeout_penalty_state",
            "update_decision_timeout_penalty_state",
            "decision_timeout_penalty_snapshot",
            "build_native_timeout_penalty_state",
            "update_native_timeout_penalty_state",
            "native_timeout_penalty_snapshot",
        ),
    ),
    (
        ".path_utils",
        (
            "ensure_dir",
            "ensure_parent_dir",
            "timestamped_results_path",
            "current_timestamp",
            "slugify_model_name",
            "build_experiment_root",
            "build_model_root",
            "build_model_run_dir",
            "ensure_experiment_layout",
            "write_json_atomic",
            "read_json",
        ),
    ),
    (
        ".energy_monitor",
        (
            "TOKEN_COUNT_METHOD",
            "estimate_generated_tokens",
            "load_idle_calibration",
            "save_idle_calibration",
            "enrich_episode_energy_metrics",
            "summarize_energy_latency_episodes",
            "create_energy_monitor",
            "system_hardware_snapshot",
            "build_energy_tradeoff_summary",
        ),
    ),
    (
        ".safety_shields",
        (
            "SafetyShieldResult",
            "apply_lane_change_safety_shield",
            "apply_low_speed_recovery_shield",
            "apply_longitudinal_safety_shield",
        ),
    ),
    (
        ".scientific_reporting",
        (
            "annotate_aggregate_with_scientific_reporting",
            "build_primary_metric_spec",
            "write_scientific_analysis_artifacts",
        ),
    ),
    (
        ".dilu_scoring",
        (
            "BALANCED_DRIVING_SCORE_POLICY_VERSION",
            "SPLIT_SCORING_POLICY_VERSION",
            "SPLIT_SCORE_FIELDS",
            "compute_split_scores_for_episode",
        ),
    ),
    (
        ".non_llm_baselines",
        (
            "BaselineDecision",
            "BaselinePolicy",
            "BaselineSpec",
            "DEFAULT_BASELINE_NAMES",
            "EXPERT_BASELINE_NAME",
            "baseline_names_for_levels",
            "configure_true_idm_ego",
            "get_baseline_spec",
            "iter_baseline_specs",
            "parse_baseline_levels",
            "resolve_baseline_names",
        ),
    ),
    (
        ".harness_config",
        (
            "ConditionSpec",
            "ExecutionMode",
            "FallbackPolicy",
            "HarnessConfig",
            "OutputEnforcement",
            "PolicyContent",
            "ThinkMode",
            "TransportProfile",
            "resolve_main_conditions",
        ),
    ),
    (
        ".campaign_attempts",
        (
            "AttemptStatus",
            "ScientificAttemptLedger",
            "ScientificAttemptRecord",
            "ScientificAttemptWriteError",
        ),
    ),
    (
        ".scientific_runtime",
        (
            "RuntimeLockBinding",
            "ScientificEpisodeIdentity",
            "ScientificEpisodeRuntime",
            "VerifiedRuntimeLockBinding",
            "build_scientific_episode_runtime",
        ),
    ),
    (
        "._scientific_runtime_binding",
        ("load_verified_runtime_lock_binding",),
    ),
    (".scientific_trace", ("ScientificTraceWriter",)),
)

_LAZY_EXPORTS = MappingProxyType(
    {
        name: (module_name, name)
        for module_name, names in _EXPORT_GROUPS
        for name in names
    }
)


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(importlib.import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})


__all__ = tuple(_LAZY_EXPORTS)

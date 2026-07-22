from __future__ import annotations

import math
from typing import Mapping


def benchmark_failure_reason(
    *,
    completed: bool,
    crashed: bool,
    episode_stop_reason: str,
) -> str | None:
    if completed:
        return None
    if crashed:
        return "crash"
    if episode_stop_reason in {"episode_error", "episode_timeout_cap", "error"}:
        return episode_stop_reason
    return "task_not_completed"


def policy_frequency(env: object | None) -> float:
    config = getattr(getattr(env, "unwrapped", None), "config", {}) or {}
    return float(config.get("policy_frequency", 1.0) or 1.0)


def env_lane_rank(env: object | None) -> int | None:
    vehicle = getattr(getattr(env, "unwrapped", None), "vehicle", None)
    lane_index = getattr(vehicle, "lane_index", None)
    if not lane_index or len(lane_index) < 3:
        return None
    return int(lane_index[2])


def env_x(env: object | None) -> float | None:
    vehicle = getattr(getattr(env, "unwrapped", None), "vehicle", None)
    try:
        return float(vehicle.position[0])
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def passed_target_ids(
    env: object,
    target_vehicle_id: str | None,
    pass_margin_m: float,
) -> tuple[str, ...]:
    if target_vehicle_id is None:
        return ()
    ego_x = env_x(env)
    road = getattr(getattr(env, "unwrapped", None), "road", None)
    for vehicle in tuple(getattr(road, "vehicles", ()) or ()):
        vehicle_id = str(getattr(vehicle, "dilu_benchmark_id", "") or "")
        if vehicle_id != target_vehicle_id:
            continue
        try:
            target_x = float(vehicle.position[0])
        except (AttributeError, IndexError, TypeError, ValueError):
            return ()
        if ego_x is not None and ego_x >= target_x + pass_margin_m:
            return (vehicle_id,)
    return ()


def optional_action(value: object) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed in range(5) else None


def shield_overridden(context: Mapping[str, object]) -> bool:
    explicit = context.get("shield_overridden")
    if explicit is not None:
        return bool(explicit)
    before = optional_action(context.get("shield_fallback_modified_action_id"))
    after = optional_action(context.get("shield_executed_action_id"))
    return before is not None and after is not None and before != after


def is_stress_v3_case(case: object) -> bool:
    if not isinstance(case, Mapping):
        return False
    value = case.get("stress_v3")
    return (
        isinstance(value, Mapping) and value.get("artifact_type") == "stress_v3_case_v1"
    )


def validate_optional_action(name: str, value: object) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value not in range(5)
    ):
        raise ValueError(f"{name} must be a canonical action ID.")


def validate_unique_texts(name: str, values: object) -> None:
    if not isinstance(values, tuple) or len(values) != len(set(values)):
        raise ValueError(f"{name} must be a unique tuple.")
    for value in values:
        require_text(name, value)


def require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


def require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")


def require_nonnegative_float(name: str, value: object) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be a nonnegative finite number.")


__all__ = [
    "benchmark_failure_reason",
    "env_lane_rank",
    "env_x",
    "is_stress_v3_case",
    "optional_action",
    "passed_target_ids",
    "policy_frequency",
    "require_nonnegative_float",
    "require_nonnegative_int",
    "require_text",
    "shield_overridden",
    "validate_optional_action",
    "validate_unique_texts",
]

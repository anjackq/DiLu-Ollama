from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


OBSERVABLE_SNAPSHOT_SCHEMA = "stress_v3_observable_snapshot_v1"


@dataclass(frozen=True)
class ObservedVehicle:
    track_id: str
    lane_rank: int
    x_m: float
    speed_mps: float


@dataclass(frozen=True)
class ObservedState:
    decision_index: int
    ego_lane_rank: int
    ego_x_m: float
    ego_speed_mps: float
    vehicles: tuple[ObservedVehicle, ...]


def parse_snapshot(snapshot: Mapping[str, object]) -> ObservedState:
    if not isinstance(snapshot, Mapping):
        raise ValueError("Observable snapshot must be a mapping.")
    expected = {"snapshot_schema", "decision_index", "ego", "vehicles"}
    unexpected = set(snapshot) - expected
    missing = expected - set(snapshot)
    if unexpected or missing:
        raise ValueError(
            "unexpected observable snapshot fields: "
            f"missing={sorted(missing)}, extra={sorted(unexpected)}"
        )
    if snapshot["snapshot_schema"] != OBSERVABLE_SNAPSHOT_SCHEMA:
        raise ValueError("Observable snapshot schema is not supported.")
    decision_index = snapshot["decision_index"]
    require_nonnegative_int("decision_index", decision_index)
    ego = _parse_ego(snapshot["ego"])
    vehicles_raw = snapshot["vehicles"]
    if not isinstance(vehicles_raw, Sequence) or isinstance(vehicles_raw, str):
        raise ValueError("Observable vehicles must be a sequence.")
    vehicles = tuple(_parse_vehicle(item, ego) for item in vehicles_raw)
    identifiers = tuple(item.track_id for item in vehicles)
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Observable vehicle track IDs must be unique.")
    return ObservedState(
        decision_index=decision_index,
        ego_lane_rank=ego[0],
        ego_x_m=ego[1],
        ego_speed_mps=ego[2],
        vehicles=vehicles,
    )


def nearest_front(
    state: ObservedState,
    lane_rank: int,
) -> ObservedVehicle | None:
    candidates = tuple(
        item
        for item in state.vehicles
        if item.lane_rank == lane_rank and item.x_m > state.ego_x_m
    )
    return min(candidates, key=lambda item: item.x_m, default=None)


def nearest_rear(
    state: ObservedState,
    lane_rank: int,
) -> ObservedVehicle | None:
    candidates = tuple(
        item
        for item in state.vehicles
        if item.lane_rank == lane_rank and item.x_m < state.ego_x_m
    )
    return max(candidates, key=lambda item: item.x_m, default=None)


def front_ttc(
    state: ObservedState,
    lead: ObservedVehicle | None,
) -> float | None:
    if lead is None:
        return None
    closing_speed = state.ego_speed_mps - lead.speed_mps
    if closing_speed <= 1e-9:
        return None
    return max(lead.x_m - state.ego_x_m, 0.0) / closing_speed


def require_positive_float(name: str, value: object) -> None:
    if finite_float(name, value) <= 0.0:
        raise ValueError(f"{name} must be positive.")


def require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")


def require_uint32(name: str, value: object) -> None:
    require_nonnegative_int(name, value)
    if value > 0xFFFFFFFF:
        raise ValueError(f"{name} must be a uint32 integer.")


def require_text(name: str, value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty canonical text.")


def _parse_ego(value: object) -> tuple[int, float, float]:
    expected = {"lane_rank", "x_m", "speed_mps"}
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(
            "Observable ego state must contain only lane_rank, x_m, speed_mps."
        )
    lane_rank = value["lane_rank"]
    require_nonnegative_int("ego.lane_rank", lane_rank)
    return (
        lane_rank,
        finite_float("ego.x_m", value["x_m"]),
        _speed("ego.speed_mps", value["speed_mps"]),
    )


def _parse_vehicle(
    value: object,
    ego: tuple[int, float, float],
) -> ObservedVehicle:
    if not isinstance(value, Mapping):
        raise ValueError("Observable vehicle must be a mapping.")
    allowed = {
        "track_id",
        "lane_rank",
        "lane_offset",
        "x_m",
        "x_offset_m",
        "speed_mps",
    }
    if set(value) - allowed:
        raise ValueError("Observable vehicle contains privileged fields.")
    track_id = value.get("track_id")
    require_text("track_id", track_id)
    return ObservedVehicle(
        track_id=track_id,
        lane_rank=_resolve_lane_rank(value, ego[0]),
        x_m=_resolve_x(value, ego[1]),
        speed_mps=_speed("vehicle.speed_mps", value.get("speed_mps")),
    )


def _resolve_lane_rank(value: Mapping[str, object], ego_lane_rank: int) -> int:
    lane_rank = value.get("lane_rank")
    lane_offset = value.get("lane_offset")
    if lane_rank is None and lane_offset is None:
        raise ValueError("Observable vehicle requires lane_rank or lane_offset.")
    if lane_rank is None:
        if isinstance(lane_offset, bool) or not isinstance(lane_offset, int):
            raise ValueError("vehicle.lane_offset must be an integer.")
        lane_rank = ego_lane_rank + lane_offset
    require_nonnegative_int("vehicle.lane_rank", lane_rank)
    if lane_offset is not None and lane_rank != ego_lane_rank + int(lane_offset):
        raise ValueError("Vehicle lane rank and offset disagree.")
    return lane_rank


def _resolve_x(value: Mapping[str, object], ego_x_m: float) -> float:
    x_m = value.get("x_m")
    x_offset_m = value.get("x_offset_m")
    if x_m is None and x_offset_m is None:
        raise ValueError("Observable vehicle requires x_m or x_offset_m.")
    resolved = (
        ego_x_m + finite_float("vehicle.x_offset_m", x_offset_m)
        if x_m is None
        else finite_float("vehicle.x_m", x_m)
    )
    if x_offset_m is not None and not math.isclose(
        resolved,
        ego_x_m + finite_float("vehicle.x_offset_m", x_offset_m),
        abs_tol=1e-9,
    ):
        raise ValueError("Vehicle position and offset disagree.")
    return resolved


def _speed(name: str, value: object) -> float:
    speed = finite_float(name, value)
    if speed < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    return speed


def finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be a finite number.")
    return parsed


__all__ = [
    "ObservedState",
    "ObservedVehicle",
    "front_ttc",
    "nearest_front",
    "nearest_rear",
    "parse_snapshot",
    "require_nonnegative_int",
    "require_positive_float",
    "require_text",
    "require_uint32",
]

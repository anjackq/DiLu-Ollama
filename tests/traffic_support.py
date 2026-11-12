"""Shared helpers for the Traffic V3 tests."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
from highway_env.road.road import Road

from dilu.runtime.config_loader import load_runtime_config
from dilu.runtime.highway_env_config import resolve_simulation_env_bundle
from dilu.traffic.profiles import DriverProfile, IdmParams, MobilParams

REPO_ROOT = Path(__file__).resolve().parents[1]

_NORMAL_IDM = IdmParams(v0_mps=25.0, time_headway_s=1.45, min_gap_m=2.85, accel_mps2=1.55, decel_mps2=2.6)
_NORMAL_MOBIL = MobilParams(politeness=0.25, threshold_mps2=0.2, safe_decel_mps2=3.0, keep_right_bias_mps2=0.2)

# Frozen V5 c000 (qwen_06b) episodes: idle fallback, unshielded -> (steps, crashed, avg ego speed).
GOLDEN_V5_IDLE = {
    "dense_four_lane_flow_009": (5, True, 21.1661),
    "false_opening_stability_012": (26, False, 24.0),
    "mandatory_overtake_slow_lead_008": (3, True, 20.096),
}

V3_ENV_MAP = {
    "highway-fast-v0": {
        "lanes_count": 3,
        "vehicles_count": 0,
        "duration": 60,
        "simulation_frequency": 5,
        "policy_frequency": 1,
        "action": {"type": "DiscreteMetaAction", "target_speeds": [0, 5, 10, 15, 20, 25, 30]},
    }
}


def normal_profile(**overrides: Any) -> DriverProfile:
    """A car with the middle of the "normal" driver ranges; overrides name IDM or MOBIL fields."""
    idm_fields = {f.name for f in dataclasses.fields(IdmParams)}
    mobil_fields = {f.name for f in dataclasses.fields(MobilParams)}
    unknown = set(overrides) - idm_fields - mobil_fields
    if unknown:
        raise TypeError(f"Unknown profile fields: {sorted(unknown)}")
    idm = dataclasses.replace(_NORMAL_IDM, **{k: v for k, v in overrides.items() if k in idm_fields})
    mobil = dataclasses.replace(_NORMAL_MOBIL, **{k: v for k, v in overrides.items() if k in mobil_fields})
    return DriverProfile(vehicle_class="car", length_m=5.0, driver_type="normal", idm=idm, mobil=mobil)


def advance(road: Road, seconds: float, dt: float = 0.2) -> None:
    """Advance a bare road (no env) by ``seconds``."""
    for _ in range(int(round(seconds / dt))):
        road.act()
        road.step(dt)


def legacy_case(case_id: str) -> dict[str, Any]:
    path = REPO_ROOT / "benchmarks" / "dilu_highway_reactive_stress_v2" / "cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    return copy.deepcopy(next(case for case in cases if case["case_id"] == case_id))


def v5_env_map() -> dict[str, Any]:
    runtime = load_runtime_config(str(REPO_ROOT / "configs" / "iclr2027" / "minimal_factorial_runtime.yaml"))
    bundle = resolve_simulation_env_bundle(
        runtime,
        show_trajectories=False,
        render_agent=False,
        env_id_override="highway-fast-v0",
        native_env_defaults_override=True,
        require_discrete_meta_action=True,
    )
    return dict(bundle["env_config_map"])


def v3_case(
    *,
    density: float = 18.0,
    traffic_seed: int = 11,
    ego: dict[str, Any] | None = None,
    road: dict[str, Any] | None = None,
    ramp_flow: float = 600.0,
    exit_share: float = 0.2,
    truck_share: float = 0.12,
    case_id: str = "v3_test",
    time_limit_sec: float = 60,
    motifs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "category": "v3_background",
        "instruction": "Drive safely and efficiently in traffic.",
        "seed": traffic_seed,
        "time_limit_sec": time_limit_sec,
        "success_criteria": {},
        "scenario_spec": {
            "schema": "scenario_spec_v3",
            "road": road
            or {
                "lanes": 3,
                "length_m": 3000.0,
                "on_ramps": [{"position_m": 900.0, "accel_lane_m": 250.0}],
                "off_ramps": [{"position_m": 1800.0, "decel_lane_m": 150.0}],
            },
            "ego": ego or {"lane_kind": "main", "lane_from_left": 1, "x_m": 300.0, "speed_mps": 25.0},
            "traffic": {
                "parameter_set": "fallback_textbook_v1",
                "traffic_seed": traffic_seed,
                "density_veh_per_km_per_lane": density,
                "truck_share": truck_share,
                "ramp_flow_veh_per_h": ramp_flow,
                "exit_share": exit_share,
            },
            "motifs": list(motifs or []),
        },
    }


def place_default_idm(env: gym.Env, *, lane_from_left: int, x_m: float, speed_mps: float, target_speed_mps: float):
    """Plain highway-env IDMVehicle (default parameters, no lane changes) on a main lane."""
    from highway_env.vehicle.behavior import IDMVehicle

    from dilu.traffic.road_builder import locate_lane

    road = env.unwrapped.road
    index, local = locate_lane(road, kind="main", x_m=x_m, lane_from_left=lane_from_left)
    lane = road.network.get_lane(index)
    vehicle = IDMVehicle(
        road,
        lane.position(local, 0.0),
        heading=lane.heading_at(local),
        speed=speed_mps,
        target_lane_index=index,
        target_speed=target_speed_mps,
        enable_lane_change=False,
    )
    vehicle.check_collisions = True
    road.vehicles.append(vehicle)
    return vehicle


def stepper_with(*, ego_lane_from_left: int, ego_x_m: float, ego_speed_mps: float, npcs=()):
    """Stepper on a plain 3-lane, 3000 m v3 road without background traffic, plus hand-placed NPCs."""
    from dilu.traffic.stepper import CaseStepper

    case = v3_case(
        density=0.0,
        ramp_flow=0.0,
        exit_share=0.0,
        ego={"lane_kind": "main", "lane_from_left": ego_lane_from_left, "x_m": ego_x_m, "speed_mps": ego_speed_mps},
        road={"lanes": 3, "length_m": 3000.0, "on_ramps": [], "off_ramps": []},
    )
    stepper = CaseStepper.start(case, env_config_map=V3_ENV_MAP)
    for npc in npcs:
        place_default_idm(stepper.env, **npc)
    return stepper


def make_env(case: dict[str, Any], render_mode: str | None = None) -> gym.Env:
    env = gym.make("highway-fast-v0", render_mode=render_mode)
    env.unwrapped.configure(copy.deepcopy(V3_ENV_MAP["highway-fast-v0"]))
    env.reset(seed=int(case["seed"]))
    return env


def motif_stepper(
    motifs: list[dict[str, Any]],
    *,
    ego: dict[str, Any] | None = None,
    road: dict[str, Any] | None = None,
    density: float = 0.0,
    ramp_flow: float = 0.0,
    time_limit_sec: float = 60,
    traffic_seed: int = 11,
):
    """Stepper on a v3 case with the given motifs (default: plain 3-lane 3000 m road, no traffic)."""
    from dilu.traffic.stepper import CaseStepper

    case = v3_case(
        density=density,
        ramp_flow=ramp_flow,
        exit_share=0.0,
        traffic_seed=traffic_seed,
        ego=ego or {"lane_kind": "main", "lane_from_left": 1, "x_m": 100.0, "speed_mps": 25.0},
        road=road or {"lanes": 3, "length_m": 3000.0, "on_ramps": [], "off_ramps": []},
        motifs=motifs,
        time_limit_sec=time_limit_sec,
    )
    return CaseStepper.start(case, env_config_map=V3_ENV_MAP)

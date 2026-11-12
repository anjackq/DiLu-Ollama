"""``scenario_spec_v3``: install Traffic V3 into a highway-env episode and step it.

Dispatched from the two existing scenario hooks
(``apply_highway_scenario_spec`` / ``apply_highway_scenario_events``), so the LLM
runner, the matched calibration and the baseline evaluator share one path. All
per-episode state lives on ``env.unwrapped.dilu_traffic_v3`` so a deep copy of the
environment (oracle branching) carries it.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .motifs import Motif, MotifStatus, build_motif
from .profiles import PARAMETER_SETS, parameter_set_sha256
from .road_builder import LaneDrop, OffRamp, OnRamp, RoadSpec, build_road, locate_lane
from .treadmill import Treadmill, TreadmillConfig

logger = logging.getLogger(__name__)

SCHEMA_V3 = "scenario_spec_v3"


@dataclass(frozen=True)
class EgoSpec:
    lane_kind: Literal["main", "ramp", "acceleration"]
    lane_from_left: int
    x_m: float
    speed_mps: float
    ramp_index: int = 0


@dataclass(frozen=True)
class TrafficSpec:
    parameter_set: str
    traffic_seed: int
    density_veh_per_km_per_lane: float
    truck_share: float
    ramp_flow_veh_per_h: float
    exit_share: float


@dataclass(frozen=True)
class ScenarioSpecV3:
    road: RoadSpec
    ego: EgoSpec
    traffic: TrafficSpec
    motifs: tuple[Mapping[str, Any], ...] = ()

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ScenarioSpecV3:
        if raw.get("schema") != SCHEMA_V3:
            raise ValueError(f"Not a {SCHEMA_V3} scenario.")
        road = dict(raw["road"])
        road_spec = RoadSpec(
            lanes=int(road["lanes"]),
            length_m=float(road["length_m"]),
            on_ramps=tuple(OnRamp(**r) for r in road.get("on_ramps", ())),
            off_ramps=tuple(OffRamp(**r) for r in road.get("off_ramps", ())),
            lane_drops=tuple(LaneDrop(**d) for d in road.get("lane_drops", ())),
            speed_limit_mps=float(road.get("speed_limit_mps", 30.0)),
        )
        road_spec.validate()
        traffic = TrafficSpec(**dict(raw["traffic"]))
        if traffic.parameter_set not in PARAMETER_SETS:
            raise ValueError(f"Unknown parameter set: {traffic.parameter_set}.")
        return cls(road_spec, EgoSpec(**dict(raw["ego"])), traffic, tuple(raw.get("motifs", ())))


@dataclass
class TrafficV3State:
    """Mutable per-episode state; lives on the env so deep copies carry it."""

    spec: ScenarioSpecV3
    treadmill: Treadmill
    parameter_set: str
    parameter_set_sha256: str
    motifs: list[Motif] = field(default_factory=list)


def motif_statuses(env: Any) -> list[MotifStatus]:
    """Objective status of every installed motif (empty for a non-v3 episode)."""
    state = getattr(env.unwrapped, "dilu_traffic_v3", None)
    return [] if state is None else [m.status(env) for m in state.motifs]


def _status_dicts(env: Any) -> list[dict[str, Any]]:
    return [dataclasses.asdict(status) for status in motif_statuses(env)]


def is_v3_case(case: Mapping[str, Any] | None) -> bool:
    spec = (case or {}).get("scenario_spec")
    return isinstance(spec, Mapping) and spec.get("schema") == SCHEMA_V3


def install_traffic_v3(env: Any, case: Mapping[str, Any]) -> dict[str, Any]:
    spec = ScenarioSpecV3.from_mapping(case["scenario_spec"])
    u = env.unwrapped
    road = build_road(spec.road, u.np_random, record_history=bool(u.config.get("show_trajectories", False)))
    ego = u.vehicle
    if spec.ego.lane_kind == "main":
        lane_index, local = locate_lane(road, kind="main", x_m=spec.ego.x_m, lane_from_left=spec.ego.lane_from_left)
    else:
        lane_index, local = locate_lane(road, kind=spec.ego.lane_kind, x_m=spec.ego.x_m, ramp_index=spec.ego.ramp_index)
    lane = road.network.get_lane(lane_index)
    ego.road = road
    ego.lane_index, ego.lane, ego.target_lane_index = lane_index, lane, lane_index
    ego.position = np.array(lane.position(local, 0.0), dtype=float)
    ego.heading = float(lane.heading_at(local))
    ego.speed = float(spec.ego.speed_mps)
    if hasattr(ego, "speed_to_index"):
        ego.speed_index = ego.speed_to_index(ego.speed)
        ego.target_speed = ego.index_to_speed(ego.speed_index)
    else:
        ego.target_speed = ego.speed
    ego.check_collisions = True
    ego.crashed = False
    ego.dilu_is_ego = True  # motif actors recognise the ego by this tag
    road.vehicles = [ego]
    ego.plan_route_to(road.dilu_main_edges[-1][1])
    u.road = road

    params = PARAMETER_SETS[spec.traffic.parameter_set]()
    treadmill = Treadmill(
        TreadmillConfig(
            density_veh_per_km_per_lane=spec.traffic.density_veh_per_km_per_lane,
            ramp_flow_veh_per_h=spec.traffic.ramp_flow_veh_per_h,
            exit_share=spec.traffic.exit_share,
            truck_share=spec.traffic.truck_share,
        ),
        params,
        spec.road,
        np.random.default_rng(spec.traffic.traffic_seed),
    )
    npc_count = treadmill.populate(road, ego)  # may lower ego.speed to a safe start behind its leader
    if hasattr(ego, "target_speeds"):
        # largest discrete target speed not above the (possibly lowered) start speed
        index = int(np.searchsorted(ego.target_speeds, float(ego.speed) + 1e-9, side="right")) - 1
        ego.speed_index = max(0, index)
        ego.target_speed = ego.index_to_speed(ego.speed_index)
    u.dilu_traffic_v3 = TrafficV3State(spec, treadmill, params.name, parameter_set_sha256(params))
    # Motifs draw from their own stream so adding one never changes the background traffic.
    motif_rng = np.random.default_rng([spec.traffic.traffic_seed, 1])
    for motif_spec in spec.motifs:
        motif = build_motif(motif_spec)
        motif.install(env, motif_rng)
        u.dilu_traffic_v3.motifs.append(motif)
    return {
        "benchmark_scenario_spec_applied": True,
        "scenario_schema": SCHEMA_V3,
        "traffic_v3": {
            "parameter_set": params.name,
            "parameter_set_sha256": u.dilu_traffic_v3.parameter_set_sha256,
            "npc_count": npc_count,
            "road": dataclasses.asdict(spec.road),
        },
        "motif_status": _status_dicts(env),
    }


def step_traffic_v3(env: Any, case: Mapping[str, Any], *, step_idx: int) -> dict[str, Any]:
    u = env.unwrapped
    state: TrafficV3State = u.dilu_traffic_v3
    dt_s = 1.0 / float(u.config.get("policy_frequency", 1))
    events = state.treadmill.update(u.road, u.vehicle, dt_s)
    for motif in state.motifs:
        motif.update(env, step_idx)
    return {
        "benchmark_events_applied": False,
        "benchmark_event_step": int(step_idx),
        "benchmark_events": [],
        "traffic_v3_step": dataclasses.asdict(events),
        "motif_status": _status_dicts(env),
    }


__all__ = [
    "SCHEMA_V3",
    "EgoSpec",
    "ScenarioSpecV3",
    "TrafficSpec",
    "TrafficV3State",
    "install_traffic_v3",
    "is_v3_case",
    "motif_statuses",
    "step_traffic_v3",
]

"""Suite templates (spec section 7) and their parameter samplers (ranges from spec section 6).

``reactive_v2``: background on roads with ramps, at most one mild motif, not tuned to make
idle fail. ``stress_v3``: moderate/dense background plus one primary motif per template.
A sampler returns the road, ego and motif list of one instance; ``sample_instance`` wraps it
into a case whose ``seed`` is the traffic seed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .profiles import fallback_parameter_set

logger = logging.getLogger(__name__)

LANES = 3
EGO_X_M = 300.0
REACTIVE_TIME_S = 60
STRESS_TIME_S = 45
DEFAULT_INSTRUCTION = "Drive safely and efficiently in traffic."
Sampler = Callable[[np.random.Generator], dict[str, Any]]


@dataclass(frozen=True)
class Template:
    name: str
    suite: str
    primary: str | None
    mirrorable: bool
    bands: tuple[str, ...]
    time_limit_sec: int
    sampler: Sampler
    truck_share: tuple[float, float] = (0.10, 0.15)
    ramp_flow: tuple[float, float] = (300.0, 900.0)


def _u(rng: np.random.Generator, lo: float, hi: float) -> float:
    return round(float(rng.uniform(lo, hi)), 2)


def _road(*, on_ramps=(), off_ramps=(), lane_drops=(), length_m: float = 3500.0) -> dict[str, Any]:
    return {"lanes": LANES, "length_m": length_m, "on_ramps": list(on_ramps), "off_ramps": list(off_ramps),
            "lane_drops": list(lane_drops)}


def _standard_road() -> dict[str, Any]:
    return _road(on_ramps=[{"position_m": 900.0, "accel_lane_m": 250.0}],
                 off_ramps=[{"position_m": 1800.0, "decel_lane_m": 150.0}])


def _ego(lane: int, speed: float = 25.0, x_m: float = EGO_X_M) -> dict[str, Any]:
    return {"lane_kind": "main", "lane_from_left": int(lane), "x_m": x_m, "speed_mps": speed}


def _speed(rng: np.random.Generator) -> float:
    return float(rng.choice([20.0, 25.0]))


def _motif(kind: str, **params: Any) -> dict[str, Any]:
    return {"type": kind, "params": params}


def _instance(road, ego, motifs=(), instruction: str = DEFAULT_INSTRUCTION) -> dict[str, Any]:
    return {"road": road, "ego": ego, "motifs": list(motifs), "instruction": instruction}


def _side_for(rng: np.random.Generator, lane: int) -> str:
    options = [side for side, other in (("left", lane - 1), ("right", lane + 1)) if 0 <= other < LANES]
    return str(rng.choice(options))


# ---- reactive_v2 -------------------------------------------------------------------------
def _background(rng: np.random.Generator) -> dict[str, Any]:
    return _instance(_standard_road(), _ego(int(rng.integers(0, LANES)), _speed(rng)))


def _exit_route(rng: np.random.Generator) -> dict[str, Any]:
    exit_x = EGO_X_M + _u(rng, 400.0, 800.0)
    road = _road(on_ramps=[{"position_m": 2200.0, "accel_lane_m": 250.0}],
                 off_ramps=[{"position_m": exit_x, "decel_lane_m": 150.0}])
    distance = int(round(exit_x - EGO_X_M, -1))
    return _instance(road, _ego(int(rng.integers(0, 2)), _speed(rng)), [_motif("take_exit", exit_x_m=exit_x)],
                     f"Leave the highway at the next exit, on the right about {distance} m ahead.")


def _ramp_rich(rng: np.random.Generator) -> dict[str, Any]:
    road = _road(on_ramps=[{"position_m": 900.0, "accel_lane_m": 250.0}, {"position_m": 1600.0, "accel_lane_m": 250.0}],
                 off_ramps=[{"position_m": 2400.0, "decel_lane_m": 150.0}])
    return _instance(road, _ego(int(rng.integers(0, LANES)), _speed(rng)))


# ---- stress_v3 -----------------------------------------------------------------------------
def _cut_in(rng: np.random.Generator) -> dict[str, Any]:
    lane = int(rng.integers(0, LANES))
    gap = _u(rng, 8.0, 25.0)
    motif = _motif("cut_in", gap_m=gap, dv_mps=_u(rng, -8.0, 2.0), side=_side_for(rng, lane), dx_m=round(gap + _u(rng, 15.0, 35.0), 2))
    return _instance(_road(), _ego(lane, _speed(rng)), [motif])


def _hard_brake(rng: np.random.Generator) -> dict[str, Any]:
    speed, tau = _speed(rng), _u(rng, 1.0, 2.0)
    dx = round(tau * speed + 5.0 + _u(rng, 10.0, 30.0), 2)  # trigger after the leader's 3 m/s offset closes the extra gap
    motif = _motif("hard_brake_leader", decel_mps2=_u(rng, 3.0, 8.0), v_end_mps=_u(rng, 0.0, 15.0), trigger_time_gap_s=tau, dx_m=dx)
    return _instance(_road(), _ego(int(rng.integers(0, LANES)), speed), [motif])


def _slow_truck(rng: np.random.Generator) -> dict[str, Any]:
    motif = _motif("slow_truck", v0_mps=_u(rng, 15.0, 20.0), dx_m=_u(rng, 80.0, 150.0))
    return _instance(_road(), _ego(int(rng.integers(1, LANES)), _speed(rng)), [motif],
                     "Drive efficiently: do not stay stuck behind slow vehicles when a safe gap exists.")


def _closing_gap(rng: np.random.Generator) -> dict[str, Any]:
    lane = int(rng.integers(0, LANES))
    motif = _motif("closing_gap", dv_mps=_u(rng, 6.0, 12.0), distance_m=_u(rng, 20.0, 60.0), side=_side_for(rng, lane))
    return _instance(_road(), _ego(lane, _speed(rng)), [motif])


def _work_zone(rng: np.random.Generator) -> dict[str, Any]:
    lane = int(rng.choice([0, LANES - 1]))
    drop = {"position_m": EGO_X_M + _u(rng, 150.0, 300.0), "lane_from_left": lane, "taper_m": 60.0}
    return _instance(_road(lane_drops=[drop]), _ego(lane, _speed(rng)), [_motif("work_zone")],
                     "A lane ahead is closed by a work zone; merge safely and keep moving.")


def _ramp_merge(rng: np.random.Generator) -> dict[str, Any]:
    ramp = {"position_m": EGO_X_M + _u(rng, 300.0, 600.0), "accel_lane_m": 250.0}
    motif = _motif("ramp_merge", ramp_flow_veh_per_h=_u(rng, 600.0, 1500.0))
    return _instance(_road(on_ramps=[ramp]), _ego(LANES - 1, _speed(rng)), [motif])


def _ego_on_ramp(rng: np.random.Generator) -> dict[str, Any]:
    road = _road(on_ramps=[{"position_m": 900.0, "accel_lane_m": _u(rng, 150.0, 300.0)}])
    ego = {"lane_kind": "ramp", "lane_from_left": 0, "x_m": 0.0, "speed_mps": float(rng.choice([15.0, 20.0]))}
    return _instance(road, ego, [_motif("ego_on_ramp_merge")], "Merge from the on-ramp onto the highway safely.")


def _take_exit(rng: np.random.Generator) -> dict[str, Any]:
    case = _exit_route(rng)
    case["road"]["on_ramps"] = []
    return case


def _stop_and_go(rng: np.random.Generator) -> dict[str, Any]:
    amplitude = _u(rng, 5.0, 15.0)
    motif = _motif("stop_and_go_wave", amplitude_mps=amplitude, period_s=_u(rng, 8.0, 20.0), dx_m=_u(rng, 35.0, 60.0),
                   mean_speed_mps=round(amplitude + _u(rng, 0.0, 3.0), 2))
    return _instance(_road(), _ego(int(rng.integers(0, LANES)), 20.0), [motif])


def _rear_fast(rng: np.random.Generator) -> dict[str, Any]:
    motif = _motif("rear_fast_approacher", dv_mps=_u(rng, 5.0, 10.0), trigger_ttc_s=_u(rng, 4.0, 8.0))
    return _instance(_road(), _ego(int(rng.integers(0, LANES - 1)), _speed(rng)), [motif],
                     "Drive safely and keep right unless overtaking.")


def _templates() -> dict[str, Template]:
    reactive = [
        ("reactive_sparse", ("sparse",), _background, None, (0.10, 0.15), (300.0, 900.0)),
        ("reactive_moderate", ("moderate",), _background, None, (0.10, 0.15), (300.0, 900.0)),
        ("reactive_dense", ("dense",), _background, None, (0.10, 0.15), (300.0, 900.0)),
        ("reactive_truck_heavy", ("moderate",), _background, None, (0.25, 0.35), (300.0, 900.0)),
        ("reactive_exit_route", ("moderate",), _exit_route, "take_exit", (0.10, 0.15), (300.0, 900.0)),
        ("reactive_ramp_rich", ("moderate",), _ramp_rich, None, (0.10, 0.15), (900.0, 1500.0)),
    ]
    stress = [
        ("cut_in", _cut_in, True), ("hard_brake_leader", _hard_brake, False), ("slow_truck", _slow_truck, False),
        ("closing_gap", _closing_gap, True), ("work_zone", _work_zone, True), ("ramp_merge", _ramp_merge, False),
        ("ego_on_ramp_merge", _ego_on_ramp, False), ("take_exit", _take_exit, False),
        ("stop_and_go_wave", _stop_and_go, False), ("rear_fast_approacher", _rear_fast, False),
    ]
    out = {
        name: Template(name, "reactive_v2", primary, False, bands, REACTIVE_TIME_S, sampler, trucks, ramps)
        for name, bands, sampler, primary, trucks, ramps in reactive
    }
    for primary, sampler, mirrorable in stress:
        name = f"stress_{primary}"
        out[name] = Template(name, "stress_v3", primary, mirrorable, ("moderate", "dense"), STRESS_TIME_S, sampler)
    return out


TEMPLATES: Mapping[str, Template] = _templates()


def sample_instance(template: Template, rng: np.random.Generator) -> dict[str, Any]:
    """One case of ``template`` with resolved parameters; ``seed`` = a fresh traffic seed."""
    params = fallback_parameter_set()
    band = str(rng.choice(list(template.bands)))
    density = params.density_bands[band]
    inst = template.sampler(rng)
    traffic_seed = int(rng.integers(1, 2**31 - 1))
    traffic = {
        "parameter_set": params.name,
        "traffic_seed": traffic_seed,
        "density_veh_per_km_per_lane": _u(rng, density.low, density.high),
        "truck_share": _u(rng, *template.truck_share),
        "ramp_flow_veh_per_h": _u(rng, *template.ramp_flow),
        "exit_share": _u(rng, params.exit_share.low, params.exit_share.high),
    }
    return {
        "case_id": f"{template.name}_candidate",
        "category": template.name,
        "instruction": inst["instruction"],
        "seed": traffic_seed,
        "time_limit_sec": template.time_limit_sec,
        "success_criteria": {},
        "scenario_spec": {"schema": "scenario_spec_v3", "road": inst["road"], "ego": inst["ego"], "traffic": traffic,
                          "motifs": inst["motifs"]},
        "generation": {"suite": template.suite, "template": template.name, "band": band, "mirrored": False},
    }


__all__ = ["LANES", "TEMPLATES", "Template", "sample_instance"]

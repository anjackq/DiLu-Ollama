"""Parameter sets and seeded driver profiles for Traffic V3 background traffic.

A parameter set holds the ranges background traffic is sampled from. The
``fallback_textbook_v1`` set carries the textbook ranges of the Traffic V3
design (spec section 4.2); a highD/exiD-calibrated set will be registered next
to it once data access is available.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Range:
    """Closed interval sampled uniformly."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"Range low {self.low} exceeds high {self.high}.")

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.low, self.high))


@dataclass(frozen=True)
class DriverType:
    name: str
    weight: float
    time_headway_s: Range
    accel_mps2: Range
    decel_mps2: Range
    min_gap_m: Range
    politeness: Range


@dataclass(frozen=True)
class VehicleClassSpec:
    """Vehicle class; ``v0_by_lane_mps[0]`` is the rightmost lane."""

    name: str
    length_m: float
    v0_by_lane_mps: tuple[Range, ...]
    max_lane_from_right: int

    def v0_range(self, lane_from_right: int) -> Range:
        return self.v0_by_lane_mps[min(lane_from_right, len(self.v0_by_lane_mps) - 1)]


@dataclass(frozen=True)
class ParameterSet:
    name: str
    source: str
    density_bands: Mapping[str, Range]
    truck_share: Range
    exit_share: Range
    car: VehicleClassSpec
    truck: VehicleClassSpec
    car_driver_types: tuple[DriverType, ...]
    truck_driver: DriverType
    mobil_threshold_mps2: Range
    mobil_safe_decel_mps2: Range
    keep_right_bias_mps2: Range
    min_headway_s: float


@dataclass(frozen=True)
class IdmParams:
    v0_mps: float
    time_headway_s: float
    min_gap_m: float
    accel_mps2: float
    decel_mps2: float
    delta: float = 4.0


@dataclass(frozen=True)
class MobilParams:
    politeness: float
    threshold_mps2: float
    safe_decel_mps2: float
    keep_right_bias_mps2: float


@dataclass(frozen=True)
class DriverProfile:
    vehicle_class: str
    length_m: float
    driver_type: str
    idm: IdmParams
    mobil: MobilParams


def fallback_parameter_set() -> ParameterSet:
    """Textbook ranges of the Traffic V3 design (spec section 4.2)."""
    return ParameterSet(
        name="fallback_textbook_v1",
        source="Traffic V3 design rev 3, section 4.2 (textbook ranges, pre-calibration)",
        density_bands={
            "sparse": Range(8.0, 12.0),
            "moderate": Range(15.0, 22.0),
            # Plan 2 Task 1: highest density with oracle-as-policy crash <= 10 % (30, 10 seeds) +- 3
            "dense": Range(27.0, 33.0),
        },
        truck_share=Range(0.10, 0.15),
        exit_share=Range(0.10, 0.30),
        car=VehicleClassSpec(
            name="car",
            length_m=5.0,
            v0_by_lane_mps=(Range(23.0, 26.0), Range(26.0, 29.0), Range(29.0, 32.0)),
            max_lane_from_right=99,
        ),
        truck=VehicleClassSpec(
            name="truck",
            length_m=12.0,
            v0_by_lane_mps=(Range(20.0, 23.0), Range(20.0, 23.0)),
            max_lane_from_right=1,
        ),
        car_driver_types=(
            DriverType("cautious", 0.25, Range(1.6, 1.8), Range(1.0, 1.3), Range(2.0, 2.4),
                       Range(3.2, 4.0), Range(0.35, 0.5)),
            DriverType("normal", 0.55, Range(1.3, 1.6), Range(1.3, 1.8), Range(2.4, 2.8),
                       Range(2.5, 3.2), Range(0.15, 0.35)),
            DriverType("assertive", 0.20, Range(1.0, 1.3), Range(1.8, 2.5), Range(2.8, 3.5),
                       Range(2.0, 2.5), Range(0.0, 0.15)),
        ),
        truck_driver=DriverType("truck", 1.0, Range(1.5, 2.2), Range(0.6, 1.2), Range(1.5, 2.5),
                                Range(2.5, 4.0), Range(0.2, 0.5)),
        mobil_threshold_mps2=Range(0.1, 0.3),
        mobil_safe_decel_mps2=Range(2.0, 4.0),
        keep_right_bias_mps2=Range(0.1, 0.3),
        min_headway_s=1.0,
    )


PARAMETER_SETS: Mapping[str, Callable[[], ParameterSet]] = {
    "fallback_textbook_v1": fallback_parameter_set,
}


def sample_profile(
    params: ParameterSet,
    rng: np.random.Generator,
    *,
    lane_from_right: int,
    truck_share: float,
) -> DriverProfile:
    """Draw one driver profile; class, driver type and parameters in a fixed order."""
    truck_allowed = lane_from_right <= params.truck.max_lane_from_right
    is_truck = bool(rng.random() < truck_share) and truck_allowed
    vehicle_class = params.truck if is_truck else params.car
    if is_truck:
        driver = params.truck_driver
    else:
        weights = np.array([t.weight for t in params.car_driver_types], dtype=float)
        index = int(rng.choice(len(params.car_driver_types), p=weights / weights.sum()))
        driver = params.car_driver_types[index]
    idm = IdmParams(
        v0_mps=vehicle_class.v0_range(lane_from_right).sample(rng),
        time_headway_s=driver.time_headway_s.sample(rng),
        min_gap_m=driver.min_gap_m.sample(rng),
        accel_mps2=driver.accel_mps2.sample(rng),
        decel_mps2=driver.decel_mps2.sample(rng),
    )
    mobil = MobilParams(
        politeness=driver.politeness.sample(rng),
        threshold_mps2=params.mobil_threshold_mps2.sample(rng),
        safe_decel_mps2=params.mobil_safe_decel_mps2.sample(rng),
        keep_right_bias_mps2=params.keep_right_bias_mps2.sample(rng),
    )
    return DriverProfile(vehicle_class.name, vehicle_class.length_m, driver.name, idm, mobil)


def parameter_set_sha256(params: ParameterSet) -> str:
    """Canonical hash of a parameter set, recorded in provenance."""
    payload = dataclasses.asdict(params)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


__all__ = [
    "PARAMETER_SETS",
    "DriverProfile",
    "DriverType",
    "IdmParams",
    "MobilParams",
    "ParameterSet",
    "Range",
    "VehicleClassSpec",
    "fallback_parameter_set",
    "parameter_set_sha256",
    "sample_profile",
]

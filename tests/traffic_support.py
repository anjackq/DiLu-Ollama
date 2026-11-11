"""Shared helpers for the Traffic V3 tests."""

from __future__ import annotations

import dataclasses
from typing import Any

from highway_env.road.road import Road

from dilu.traffic.profiles import DriverProfile, IdmParams, MobilParams

_NORMAL_IDM = IdmParams(v0_mps=25.0, time_headway_s=1.45, min_gap_m=2.85, accel_mps2=1.55, decel_mps2=2.6)
_NORMAL_MOBIL = MobilParams(politeness=0.25, threshold_mps2=0.2, safe_decel_mps2=3.0, keep_right_bias_mps2=0.2)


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

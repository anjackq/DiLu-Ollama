"""Traffic V3 parameter sets and seeded driver profiles (plan Task 1)."""

from __future__ import annotations

import dataclasses

import numpy as np

from dilu.traffic.profiles import (
    Range,
    fallback_parameter_set,
    parameter_set_sha256,
    sample_profile,
)


def test_fallback_parameter_set_matches_spec() -> None:
    p = fallback_parameter_set()
    assert p.name == "fallback_textbook_v1"
    assert (p.density_bands["sparse"], p.density_bands["moderate"], p.density_bands["dense"]) == (
        Range(8, 12),
        Range(15, 22),
        Range(27, 33),  # re-banded by oracle solvability (Plan 2 Task 1)
    )
    assert p.truck_share == Range(0.10, 0.15)
    assert (p.car.length_m, p.truck.length_m) == (5.0, 12.0)
    assert p.car.v0_by_lane_mps == (Range(23, 26), Range(26, 29), Range(29, 32))
    assert [(t.name, t.weight) for t in p.car_driver_types] == [
        ("cautious", 0.25),
        ("normal", 0.55),
        ("assertive", 0.20),
    ]
    assert p.keep_right_bias_mps2 == Range(0.1, 0.3)


def test_sample_profile_is_deterministic() -> None:
    p = fallback_parameter_set()

    def draw():
        return sample_profile(p, np.random.default_rng(7), lane_from_right=0, truck_share=0.12)

    assert draw() == draw()


def test_trucks_only_in_the_two_right_lanes() -> None:
    p, rng = fallback_parameter_set(), np.random.default_rng(0)
    assert all(
        sample_profile(p, rng, lane_from_right=2, truck_share=1.0).vehicle_class == "car"
        for _ in range(200)
    )
    assert all(
        sample_profile(p, rng, lane_from_right=1, truck_share=1.0).vehicle_class == "truck"
        for _ in range(200)
    )


def test_sampled_values_stay_in_registered_ranges() -> None:
    p, rng = fallback_parameter_set(), np.random.default_rng(1)
    cars = [sample_profile(p, rng, lane_from_right=0, truck_share=0.0) for _ in range(1000)]
    assert all(23.0 <= c.idm.v0_mps <= 26.0 and 1.0 <= c.idm.time_headway_s <= 1.8 for c in cars)
    assert all(0.1 <= c.mobil.keep_right_bias_mps2 <= 0.3 for c in cars)


def test_parameter_set_hash_tracks_values() -> None:
    p = fallback_parameter_set()
    assert parameter_set_sha256(p).startswith("sha256:")
    assert parameter_set_sha256(p) != parameter_set_sha256(dataclasses.replace(p, min_headway_s=1.5))

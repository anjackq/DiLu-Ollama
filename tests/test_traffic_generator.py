"""Case generator: templates, sampling, mirroring, rejection sampling (Plan 2 Task 6)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from dilu.traffic.generator import (
    TEMPLATES,
    AcceptanceResult,
    GenerationError,
    accept,
    generate_suite,
    mirror,
    sample_instance,
    validate_case,
)
from dilu.traffic.suite_episodes import run_episode


def accept_all(case):
    return AcceptanceResult(True, "", True, 1)


def reject_all(case):
    return AcceptanceResult(False, "stub", False, 0)


def _motif(case, index=0):
    return case["scenario_spec"]["motifs"][index]


def test_template_counts_match_the_spec() -> None:
    suites = [t.suite for t in TEMPLATES.values()]
    assert suites.count("reactive_v2") == 6 and suites.count("stress_v3") == 10
    stress_primaries = {t.primary for t in TEMPLATES.values() if t.suite == "stress_v3"}
    assert stress_primaries == {
        "cut_in", "hard_brake_leader", "slow_truck", "closing_gap", "work_zone", "ramp_merge",
        "ego_on_ramp_merge", "take_exit", "stop_and_go_wave", "rear_fast_approacher",
    }


def test_instances_are_unique_and_seeded() -> None:
    a = generate_suite("stress_v3", generator_seed=7, instances=2, traffic_seeds=2, accept_fn=accept_all)
    b = generate_suite("stress_v3", generator_seed=7, instances=2, traffic_seeds=2, accept_fn=accept_all)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    ids = [c["case_id"] for c in a["cases"]]
    assert len(ids) == len(set(ids)) == 10 * 2 * 2
    specs = [json.dumps([c["seed"], c["scenario_spec"]], sort_keys=True) for c in a["cases"]]
    assert len(specs) == len(set(specs))  # G1: no duplicate cases
    other = generate_suite("stress_v3", generator_seed=8, instances=2, traffic_seeds=2, accept_fn=accept_all)
    assert json.dumps(other["cases"], sort_keys=True) != json.dumps(a["cases"], sort_keys=True)


def test_three_traffic_seeds_per_instance() -> None:
    suite = generate_suite("reactive_v2", generator_seed=3, instances=1, traffic_seeds=3, accept_fn=accept_all)
    assert len(suite["cases"]) == 6 * 3
    for template in {c["category"] for c in suite["cases"]}:
        group = [c for c in suite["cases"] if c["category"] == template]
        assert len({c["seed"] for c in group}) == 3
        assert len({json.dumps(c["generation"]["params"], sort_keys=True) for c in group}) == 1
        assert all(c["scenario_spec"]["traffic"]["traffic_seed"] == c["seed"] for c in group)


def test_lateral_templates_are_half_mirrored() -> None:
    suite = generate_suite("stress_v3", generator_seed=5, instances=4, traffic_seeds=1, accept_fn=accept_all)
    cut_ins = [c for c in suite["cases"] if c["category"] == "stress_cut_in"]
    assert len(cut_ins) == 4 and sum(c["generation"]["mirrored"] for c in cut_ins) == 2
    trucks = [c for c in suite["cases"] if c["category"] == "stress_slow_truck"]
    assert len(trucks) == 4 and not any(c["generation"]["mirrored"] for c in trucks)


def test_mirror_swaps_sides_or_returns_none() -> None:
    case = sample_instance(TEMPLATES["stress_cut_in"], np.random.default_rng(1))
    lane = case["scenario_spec"]["ego"]["lane_from_left"]
    side = _motif(case)["params"]["side"]
    mirrored = mirror(case)
    assert mirrored is not None
    assert mirrored["scenario_spec"]["ego"]["lane_from_left"] == 2 - lane
    assert _motif(mirrored)["params"]["side"] == {"left": "right", "right": "left"}[side]
    validate_case(mirrored)

    broken = copy.deepcopy(case)
    broken["scenario_spec"]["ego"]["lane_from_left"] = 0
    _motif(broken)["params"]["side"] = "left"
    with pytest.raises(ValueError):
        validate_case(broken)
    assert mirror(broken) is None
    assert mirror(sample_instance(TEMPLATES["stress_slow_truck"], np.random.default_rng(1))) is None


def test_sampled_instances_respect_spec_ranges() -> None:
    rng = np.random.default_rng(0)
    for _ in range(40):
        cut = _motif(sample_instance(TEMPLATES["stress_cut_in"], rng))["params"]
        assert 8.0 <= cut["gap_m"] <= 25.0 and -8.0 <= cut["dv_mps"] <= 2.0
        brake = _motif(sample_instance(TEMPLATES["stress_hard_brake_leader"], rng))["params"]
        assert 3.0 <= brake["decel_mps2"] <= 8.0 and 0.0 <= brake["v_end_mps"] <= 15.0
        assert 1.0 <= brake["trigger_time_gap_s"] <= 2.0
        truck = _motif(sample_instance(TEMPLATES["stress_slow_truck"], rng))["params"]
        assert 15.0 <= truck["v0_mps"] <= 20.0 and 80.0 <= truck["dx_m"] <= 150.0
        gap = _motif(sample_instance(TEMPLATES["stress_closing_gap"], rng))["params"]
        assert 6.0 <= gap["dv_mps"] <= 12.0 and 20.0 <= gap["distance_m"] <= 60.0
        wave = _motif(sample_instance(TEMPLATES["stress_stop_and_go_wave"], rng))["params"]
        assert 5.0 <= wave["amplitude_mps"] <= 15.0 and 8.0 <= wave["period_s"] <= 20.0
        rear = _motif(sample_instance(TEMPLATES["stress_rear_fast_approacher"], rng))["params"]
        assert 5.0 <= rear["dv_mps"] <= 10.0 and 4.0 <= rear["trigger_ttc_s"] <= 8.0
        zone = sample_instance(TEMPLATES["stress_work_zone"], rng)
        drop = zone["scenario_spec"]["road"]["lane_drops"][0]
        assert 150.0 <= drop["position_m"] - zone["scenario_spec"]["ego"]["x_m"] <= 300.0
        exit_case = sample_instance(TEMPLATES["stress_take_exit"], rng)
        assert 400.0 <= _motif(exit_case)["params"]["exit_x_m"] - exit_case["scenario_spec"]["ego"]["x_m"] <= 800.0
    for template in TEMPLATES.values():
        for _ in range(10):
            validate_case(sample_instance(template, rng))


def test_budget_exhaustion_raises_with_template_name() -> None:
    with pytest.raises(GenerationError) as info:
        generate_suite("stress_v3", generator_seed=1, instances=1, traffic_seeds=1, budget=3, accept_fn=reject_all)
    assert info.value.template.startswith("stress_") and info.value.attempts == 3
    # every template is attempted before the error is raised, so one run reports all rates
    stress = {name for name, t in TEMPLATES.items() if t.suite == "stress_v3"}
    assert set(info.value.acceptance) == stress
    assert all(m["exhausted"] and m["attempts"] == 3 and m["accepted"] == 0 for m in info.value.acceptance.values())


def test_generation_error_survives_pickling() -> None:
    # pool workers send exceptions back pickled; an unpicklable one hangs multiprocessing.Pool
    import pickle

    err = GenerationError("stress_cut_in", 7, {"stress_cut_in": {"attempts": 7}})
    again = pickle.loads(pickle.dumps(err))
    assert (again.template, again.attempts, again.acceptance) == (err.template, err.attempts, err.acceptance)
    assert str(again) == str(err)


_COUNT = {"n": 0}


def counting_accept(case):
    _COUNT["n"] += 1
    return AcceptanceResult(True, "", True, 1)


def test_cache_dir_resumes_finished_templates(tmp_path) -> None:
    kwargs = dict(generator_seed=4, instances=1, traffic_seeds=1, accept_fn=counting_accept, cache_dir=tmp_path)
    first = generate_suite("reactive_v2", **kwargs)
    calls = _COUNT["n"]
    assert calls > 0 and len(list(tmp_path.glob("*.json"))) == len(first["generator"]["acceptance"])
    second = generate_suite("reactive_v2", **kwargs)
    assert _COUNT["n"] == calls  # nothing re-run
    assert second["cases"] == first["cases"]
    generate_suite("reactive_v2", **{**kwargs, "generator_seed": 5})
    assert _COUNT["n"] > calls  # a different seed is a different job, not a cache hit


def test_generator_metadata_reports_acceptance_rates() -> None:
    calls = {"n": 0}

    def every_other(case):
        calls["n"] += 1
        return AcceptanceResult(calls["n"] % 2 == 0, "stub", True, 1)

    suite = generate_suite("reactive_v2", generator_seed=2, instances=1, traffic_seeds=1, accept_fn=every_other)
    meta = suite["generator"]
    assert meta["generator_seed"] == 2 and meta["calibration"] == "pre-calibration"
    for template, rate in meta["acceptance"].items():
        assert rate["accepted"] == 1 and rate["attempts"] >= 1


def test_accept_runs_the_oracle_and_counts_critical_decisions() -> None:
    case = sample_instance(TEMPLATES["stress_hard_brake_leader"], np.random.default_rng(4))
    case["time_limit_sec"] = 12
    case["scenario_spec"]["traffic"]["density_veh_per_km_per_lane"] = 0.0
    case["scenario_spec"]["motifs"][0]["params"].update(
        {"decel_mps2": 8.0, "v_end_mps": 0.0, "trigger_time_gap_s": 1.0, "dx_m": 30.0}
    )
    case["scenario_spec"]["ego"].update({"lane_from_left": 1, "speed_mps": 25.0})
    result = accept(case)
    record = run_episode(case, "oracle")
    assert result.critical_decisions == record.critical_while_active >= 1
    assert result.oracle_success == record.success
    assert result.accepted == (record.success and record.critical_while_active >= 1)

_COUNT2 = {"n": 0}


def counting_accept2(case):
    _COUNT2["n"] += 1
    return AcceptanceResult(True, "", True, 1)


def test_cache_misses_after_a_traffic_code_change(tmp_path, monkeypatch) -> None:
    import dilu.traffic.generator as gen

    kwargs = dict(generator_seed=4, instances=1, traffic_seeds=1, accept_fn=counting_accept2, cache_dir=tmp_path)
    generate_suite("reactive_v2", **kwargs)
    calls = _COUNT2["n"]
    monkeypatch.setattr(gen, "_code_fingerprint", lambda: "a-different-code-version")
    generate_suite("reactive_v2", **kwargs)
    assert _COUNT2["n"] > calls  # motif or oracle code changed: cached results are stale

"""Suite validity gates G1-G8 on synthetic episode records (Plan 2 Task 7)."""

from __future__ import annotations

import copy

import pytest

from dilu.traffic.suite_episodes import EpisodeRecord
from dilu.traffic.validation import CONSTANT_POLICIES, gate_report, run_gates

STRESS = "stress_v3"
BALANCED = (0, 0, 2, 2, 4, 4, 3, 1, 1, 1)  # LEFT .2, RIGHT .2, SLOWER .2, FASTER .1, IDLE .3


def _case(i: int, k: int, *, suite: str = STRESS, template: str = "stress_cut_in") -> dict:
    return {
        "case_id": f"{template}_{i:02d}_s{k}",
        "category": template,
        "seed": 1000 * i + k,
        "scenario_spec": {"schema": "scenario_spec_v3", "traffic": {"traffic_seed": 1000 * i + k}, "x": i},
        "generation": {"suite": suite, "template": template, "instance": i, "mirrored": False},
    }


def _suite(n: int = 10, seeds: int = 2, suite: str = STRESS) -> dict:
    cases = [_case(i, k, suite=suite) for i in range(n) for k in range(seeds)]
    return {"benchmark_name": f"dilu_highway_{suite}", "cases": cases, "generator": {"suite": suite}}


def rec(case: dict, policy: str, **kw) -> EpisodeRecord:
    base = dict(
        case_id=case["case_id"], category=case["category"], policy=policy, crashed=False, npc_crashed=False, steps=45,
        max_steps=45, success=True, primary=None, label_names=(), critical_decisions=0, critical_while_active=0,
        critical_best_actions=(), initial_traffic_sha=f"bg{case['seed']}",
    )
    base.update(kw)
    return EpisodeRecord(**base)


def _records(suite: dict, **overrides) -> dict[str, list[EpisodeRecord]]:
    cases = suite["cases"]
    records = {
        "oracle": [rec(c, "oracle", critical_decisions=10, critical_best_actions=BALANCED) for c in cases],
        "idm_mobil": [rec(c, "idm_mobil", success=i % 10 < 6) for i, c in enumerate(cases)],
        "idle": [rec(c, "idle", steps=45 if c["seed"] % 2 else 30) for c in cases],
    }
    for p in CONSTANT_POLICIES:
        records[p] = [rec(c, p, success=i % 10 < 2) for i, c in enumerate(cases)]
    records.update(overrides)
    return records


def _gate(gates, name):
    return next(g for g in gates if g.gate == name)


def test_all_gates_pass_on_a_good_suite() -> None:
    suite = _suite()
    gates = run_gates(suite, _records(suite))
    assert [g.gate for g in gates] == ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]
    assert all(g.passed for g in gates), [g for g in gates if not g.passed]


def test_g1_fails_on_a_duplicate_case() -> None:
    suite = _suite()
    suite["cases"].append(copy.deepcopy(suite["cases"][0]))
    suite["cases"][-1]["case_id"] = "dup"
    assert not _gate(run_gates(suite, _records(suite)), "G1").passed


def test_g2_threshold_is_70_percent_of_instances() -> None:
    suite = _suite(n=10)

    def idle(varying: int) -> list[EpisodeRecord]:
        return [
            rec(c, "idle", steps=30 if (c["generation"]["instance"] < varying and c["seed"] % 2) else 45)
            for c in suite["cases"]
        ]

    assert _gate(run_gates(suite, _records(suite, idle=idle(7))), "G2").passed
    assert not _gate(run_gates(suite, _records(suite, idle=idle(6))), "G2").passed


def test_g2_needs_the_background_to_differ_across_seeds() -> None:
    suite = _suite(n=10)
    idle = [rec(c, "idle", steps=45 if c["seed"] % 2 else 30, initial_traffic_sha="same") for c in suite["cases"]]
    assert not _gate(run_gates(suite, _records(suite, idle=idle)), "G2").passed


@pytest.mark.parametrize("crashes, passed", [(1, True), (2, False)])
def test_g3_npc_crash_rate(crashes: int, passed: bool) -> None:
    suite = _suite(n=50)  # 100 episodes
    idm = [rec(c, "idm_mobil", npc_crashed=i < crashes, success=i % 10 < 6) for i, c in enumerate(suite["cases"])]
    assert _gate(run_gates(suite, _records(suite, idm_mobil=idm)), "G3").passed is passed


@pytest.mark.parametrize("failed, passed", [(1, True), (2, False)])
def test_g3_merge_and_exit_completion(failed: int, passed: bool) -> None:
    suite = _suite(n=50)  # 100 completed merges + `failed` failed ones: 99.0 % / 98.0 %
    idm = [
        rec(c, "idm_mobil", merges_completed=1, merges_failed=int(i < failed), exits_completed=1, success=i % 10 < 6)
        for i, c in enumerate(suite["cases"])
    ]
    assert _gate(run_gates(suite, _records(suite, idm_mobil=idm)), "G3").passed is passed


def test_g3_fails_on_any_teleport() -> None:
    suite = _suite()
    idm = [rec(c, "idm_mobil", teleports=int(i == 0), success=i % 10 < 6) for i, c in enumerate(suite["cases"])]
    assert not _gate(run_gates(suite, _records(suite, idm_mobil=idm)), "G3").passed


@pytest.mark.parametrize("fails, passed", [(1, True), (2, False)])
def test_g4_oracle_success_95_percent(fails: int, passed: bool) -> None:
    suite = _suite(n=10, seeds=2)  # 20 episodes: 1 fail = 95 %, 2 = 90 %
    oracle = [
        rec(c, "oracle", success=i >= fails, critical_decisions=10, critical_best_actions=BALANCED)
        for i, c in enumerate(suite["cases"])
    ]
    assert _gate(run_gates(suite, _records(suite, oracle=oracle)), "G4").passed is passed


@pytest.mark.parametrize("wins, passed", [(3, True), (4, False)])
def test_g5_each_constant_policy_at_most_30_percent(wins: int, passed: bool) -> None:
    suite = _suite(n=5, seeds=2)  # 10 episodes
    faster = [rec(c, "always_faster+shield", success=i < wins) for i, c in enumerate(suite["cases"])]
    assert _gate(run_gates(suite, _records(suite, **{"always_faster+shield": faster})), "G5").passed is passed


@pytest.mark.parametrize("critical, passed", [(3, True), (2, False)])
def test_g6_critical_decisions_per_episode(critical: int, passed: bool) -> None:
    suite = _suite()
    oracle = [rec(c, "oracle", critical_decisions=critical, critical_best_actions=BALANCED) for c in suite["cases"]]
    assert _gate(run_gates(suite, _records(suite, oracle=oracle)), "G6").passed is passed


def test_g7_action_balance() -> None:
    suite = _suite()
    idle_heavy = (1, 1, 1, 1, 1, 0, 2, 4, 3, 0)  # IDLE .5
    oracle = [rec(c, "oracle", critical_decisions=10, critical_best_actions=idle_heavy) for c in suite["cases"]]
    gate = _gate(run_gates(suite, _records(suite, oracle=oracle)), "G7")
    assert not gate.passed and "IDLE" in gate.detail


@pytest.mark.parametrize("share, passed", [(4, True), (8, True), (3, False), (9, False)])
def test_g8_headroom_band(share: int, passed: bool) -> None:
    suite = _suite()
    idm = [rec(c, "idm_mobil", success=i % 10 < share) for i, c in enumerate(suite["cases"])]
    assert _gate(run_gates(suite, _records(suite, idm_mobil=idm)), "G8").passed is passed


def test_gate_counts_survive_step_one_crashes() -> None:
    suite = _suite()
    crash = {
        p: [rec(c, p, crashed=True, success=False, steps=1) for c in suite["cases"]]
        for p in ("oracle", "idm_mobil", "idle", *CONSTANT_POLICIES)
    }
    gates = run_gates(suite, crash)
    assert not _gate(gates, "G4").passed and _gate(gates, "G4").value == 0.0
    assert not _gate(gates, "G6").passed and _gate(gates, "G6").value == 0.0
    g7 = _gate(gates, "G7")
    assert not g7.passed and g7.detail == "no critical decisions"


def test_missing_policy_records_fail_the_gate_explicitly() -> None:
    suite = _suite()
    records = _records(suite)
    del records["always_left+shield"]
    gate = _gate(run_gates(suite, records), "G5")
    assert not gate.passed and "always_left+shield" in gate.detail


def test_reactive_suite_reports_stress_only_gates_as_not_applicable() -> None:
    suite = _suite(suite="reactive_v2")
    gates = run_gates(suite, _records(suite))
    assert {g.gate for g in gates if g.passed is None} == {"G5", "G6", "G7", "G8"}


def test_gate_report_hash_is_stable_and_content_sensitive() -> None:
    suite = _suite()
    gates = run_gates(suite, _records(suite))
    a, b = gate_report(suite, gates), gate_report(suite, gates)
    assert a["report_sha256"] == b["report_sha256"] and a["passed"] is True
    worse = run_gates(suite, _records(suite, idm_mobil=[rec(c, "idm_mobil", success=False) for c in suite["cases"]]))
    c = gate_report(suite, worse)
    assert c["report_sha256"] != a["report_sha256"] and c["passed"] is False

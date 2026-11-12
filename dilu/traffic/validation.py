"""Suite validity gates G1-G8 (spec section 10) over episode records of reference policies.

``records`` maps a policy name to its ``EpisodeRecord`` list over the suite's cases:
``oracle`` (labelled), ``idm_mobil`` (also the IDM-driven ego of the G3 census), ``idle``
(unshielded, for G2) and the five constant baselines with the shield (``CONSTANT_POLICIES``).
A gate whose records are missing or empty fails explicitly. ``passed`` is ``None`` for a gate
that is reported but not applied (G5-G8 on ``reactive_v2``). G9 (naturalism) waits for Plan 3.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .suite_episodes import EpisodeRecord

logger = logging.getLogger(__name__)

CONSTANT_BASELINES = ("idle_always", "always_left", "always_right", "always_faster", "always_slower")
CONSTANT_POLICIES = tuple(f"{name}+shield" for name in CONSTANT_BASELINES)
ACTION_NAMES = {0: "LEFT", 1: "IDLE", 2: "RIGHT", 3: "FASTER", 4: "SLOWER"}
G7_MINIMUM = {"LEFT": 0.12, "RIGHT": 0.12, "SLOWER": 0.12, "FASTER": 0.08}
G7_IDLE_MAX = 0.40


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool | None
    value: float | None
    threshold: str
    detail: str = ""


def _suite_name(case_set: Mapping[str, Any]) -> str:
    suite = case_set.get("generator", {}).get("suite")
    if suite:
        return str(suite)
    return str(case_set["cases"][0].get("generation", {}).get("suite", ""))


def _rate(values: Sequence[bool]) -> float:
    return sum(bool(v) for v in values) / len(values) if values else 0.0


def _missing(records: Mapping[str, Sequence[EpisodeRecord]], *policies: str) -> str:
    absent = [p for p in policies if not records.get(p)]
    return f"missing records: {', '.join(absent)}" if absent else ""


def case_sha(case: Mapping[str, Any]) -> str:
    blob = json.dumps({"seed": case["seed"], "scenario_spec": case["scenario_spec"]}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _g1(case_set: Mapping[str, Any]) -> GateResult:
    shas = [case_sha(c) for c in case_set["cases"]]
    unique = len(set(shas)) / len(shas) if shas else 0.0
    return GateResult("G1", unique == 1.0 and bool(shas), unique, "100 % unique", f"{len(shas)} cases")


def _g2(case_set: Mapping[str, Any], records: Mapping[str, Sequence[EpisodeRecord]]) -> GateResult:
    missing = _missing(records, "idle")
    if missing:
        return GateResult("G2", False, 0.0, ">= 70 % of instances", missing)
    idle = {r.case_id: r for r in records["idle"]}
    groups: dict[tuple, list[EpisodeRecord]] = defaultdict(list)
    for case in case_set["cases"]:
        gen = case.get("generation", {})
        if case["case_id"] in idle:
            groups[(gen.get("template"), gen.get("instance"), gen.get("mirrored"))].append(idle[case["case_id"]])
    multi = [g for g in groups.values() if len(g) >= 2]
    if not multi:
        return GateResult("G2", False, 0.0, ">= 70 % of instances", "no instance with >= 2 traffic seeds")
    sensitive = [
        len({r.initial_traffic_sha for r in g}) == len(g) and len({(r.success, r.crashed, r.steps) for r in g}) > 1
        for g in multi
    ]
    value = _rate(sensitive)
    return GateResult("G2", value >= 0.70, value, ">= 70 % of instances", f"{sum(sensitive)}/{len(multi)} instances")


def _g3(records: Mapping[str, Sequence[EpisodeRecord]]) -> GateResult:
    threshold = "NPC-only crash <= 1 %; merges/exits >= 99 %; no teleports; NPC accel in [-8, 6]"
    missing = _missing(records, "idm_mobil")
    if missing:
        return GateResult("G3", False, None, threshold, missing)
    rs = records["idm_mobil"]
    crash = _rate([r.npc_crashed for r in rs])
    merges = sum(r.merges_completed for r in rs), sum(r.merges_failed for r in rs)
    exits = sum(r.exits_completed for r in rs), sum(r.exits_missed for r in rs)
    merge_rate = merges[0] / sum(merges) if sum(merges) else 1.0
    exit_rate = exits[0] / sum(exits) if sum(exits) else 1.0
    teleports, accel = sum(r.teleports for r in rs), sum(r.accel_violations for r in rs)
    passed = crash <= 0.01 and merge_rate >= 0.99 and exit_rate >= 0.99 and teleports == 0 and accel == 0
    detail = (f"npc_crash={crash:.3f} merges={merges[0]}/{sum(merges)} exits={exits[0]}/{sum(exits)} "
              f"teleports={teleports} accel_violations={accel}")
    return GateResult("G3", passed, crash, threshold, detail)


def _g4(records: Mapping[str, Sequence[EpisodeRecord]]) -> GateResult:
    missing = _missing(records, "oracle")
    value = 0.0 if missing else _rate([r.success for r in records["oracle"]])
    return GateResult("G4", not missing and value >= 0.95, value, ">= 95 % oracle task success", missing)


def _g5(records: Mapping[str, Sequence[EpisodeRecord]]) -> GateResult:
    missing = _missing(records, *CONSTANT_POLICIES)
    if missing:
        return GateResult("G5", False, None, "each constant policy + shield <= 30 %", missing)
    rates = {p: _rate([r.success for r in records[p]]) for p in CONSTANT_POLICIES}
    worst = max(rates.values())
    detail = " ".join(f"{p}={v:.2f}" for p, v in rates.items())
    return GateResult("G5", worst <= 0.30, worst, "each constant policy + shield <= 30 %", detail)


def _g6(records: Mapping[str, Sequence[EpisodeRecord]], apply: bool) -> GateResult:
    missing = _missing(records, "oracle")
    rs = records.get("oracle") or []
    value = sum(r.critical_decisions for r in rs) / len(rs) if rs else 0.0
    passed = (not missing and value >= 3.0) if apply else None
    return GateResult("G6", passed, value, ">= 3 critical decisions per episode (oracle)", missing)


def _g7(records: Mapping[str, Sequence[EpisodeRecord]], apply: bool) -> GateResult:
    threshold = "LEFT, RIGHT, SLOWER >= 12 %; FASTER >= 8 %; IDLE <= 40 %"
    missing = _missing(records, "oracle")
    if missing:
        return GateResult("G7", False if apply else None, None, threshold, missing)
    actions = [a for r in records["oracle"] for a in r.critical_best_actions]
    if not actions:
        return GateResult("G7", False if apply else None, None, threshold, "no critical decisions")
    counts = Counter(ACTION_NAMES[a] for a in actions)
    shares = {name: counts.get(name, 0) / len(actions) for name in ACTION_NAMES.values()}
    low = [n for n, minimum in G7_MINIMUM.items() if shares[n] < minimum]
    failures = low + (["IDLE"] if shares["IDLE"] > G7_IDLE_MAX else [])
    detail = " ".join(f"{n}={v:.2f}" for n, v in shares.items()) + (f" failing: {','.join(failures)}" if failures else "")
    return GateResult("G7", (not failures) if apply else None, shares["IDLE"], threshold, detail)


def _g8(records: Mapping[str, Sequence[EpisodeRecord]], apply: bool) -> GateResult:
    missing = _missing(records, "idm_mobil")
    value = 0.0 if missing else _rate([r.success for r in records["idm_mobil"]])
    passed = (not missing and 0.40 <= value <= 0.80) if apply else None
    return GateResult("G8", passed, value, "IDM+MOBIL task success in [40 %, 80 %]", missing)


def run_gates(case_set: Mapping[str, Any], records: Mapping[str, Sequence[EpisodeRecord]]) -> list[GateResult]:
    stress = _suite_name(case_set) == "stress_v3"
    g5 = _g5(records) if stress else GateResult("G5", None, None, "stress_v3 only", "not applicable")
    return [
        _g1(case_set), _g2(case_set, records), _g3(records), _g4(records), g5,
        _g6(records, stress), _g7(records, stress), _g8(records, stress),
    ]


def _canonical(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def gate_report(case_set: Mapping[str, Any], gates: Sequence[GateResult]) -> dict[str, Any]:
    """Hashed gate report; ``passed`` is true when no applied gate failed."""
    report = {
        "suite": _suite_name(case_set),
        "benchmark_name": case_set.get("benchmark_name"),
        "n_cases": len(case_set["cases"]),
        "case_set_sha256": hashlib.sha256(_canonical(case_set["cases"]).encode("utf-8")).hexdigest(),
        "calibration": case_set.get("generator", {}).get("calibration", "pre-calibration"),
        "gates": [asdict(g) for g in gates],
        "passed": all(g.passed is not False for g in gates),
    }
    report["report_sha256"] = hashlib.sha256(_canonical(report).encode("utf-8")).hexdigest()
    return report


__all__ = ["CONSTANT_BASELINES", "CONSTANT_POLICIES", "GateResult", "case_sha", "gate_report", "run_gates"]

"""Seeded case generator: rejection sampling, mirroring and traffic seeds (spec section 7).

An instance is one sampled parameter set expanded into ``traffic_seeds`` cases. It is kept
only if every one of its cases is accepted: the oracle used as a policy solves it and, for
``stress_v3``, its primary motif produces at least one critical decision while active. A
mirrorable template's instances come in pairs (instance + left/right mirror), both accepted.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from .criticality_report import ENV_CONFIG_MAP
from .scenario_v3 import ScenarioSpecV3
from .suite_episodes import run_episode
from .templates import LANES, TEMPLATES, Template, sample_instance

logger = logging.getLogger(__name__)

SUITES = ("reactive_v2", "stress_v3")
SIDE_SWAP = {"left": "right", "right": "left"}
_SIDED = ("cut_in", "closing_gap")


@dataclass(frozen=True)
class AcceptanceResult:
    accepted: bool
    reason: str
    oracle_success: bool
    critical_decisions: int


class GenerationError(RuntimeError):
    """A template exhausted its budget. ``template``/``attempts`` name the first such template;
    ``acceptance`` holds the per-template acceptance metadata of the whole run."""

    def __init__(self, template: str, attempts: int, acceptance: Mapping[str, Any] | None = None) -> None:
        super().__init__(f"Template {template!r}: no acceptable instance within {attempts} attempts.")
        self.template = template
        self.attempts = attempts
        self.acceptance = dict(acceptance or {})

    def __reduce__(self) -> tuple[Any, ...]:  # pool workers pickle exceptions
        return (GenerationError, (self.template, self.attempts, self.acceptance))


def validate_case(case: Mapping[str, Any]) -> None:
    """Static checks that every motif of ``case`` is possible on its road; ``ValueError`` if not."""
    raw = case["scenario_spec"]
    spec = ScenarioSpecV3.from_mapping(raw)  # also validates the road
    ego, lanes = spec.ego, spec.road.lanes
    if not 0 <= ego.lane_from_left < lanes:
        raise ValueError(f"ego lane {ego.lane_from_left} does not exist")
    for motif in raw.get("motifs", ()):
        kind, params = motif["type"], motif.get("params", {})
        main = ego.lane_kind == "main"
        if kind in _SIDED:
            other = ego.lane_from_left + (-1 if params["side"] == "left" else 1)
            if not main or not 0 <= other < lanes:
                raise ValueError(f"{kind}: no lane on the {params['side']} of ego lane {ego.lane_from_left}")
        elif kind == "rear_fast_approacher" and (not main or ego.lane_from_left >= lanes - 1):
            raise ValueError("rear_fast_approacher: the ego cannot yield right from the rightmost lane")
        elif kind == "work_zone" and not any(d.position_m + d.taper_m > ego.x_m for d in spec.road.lane_drops):
            raise ValueError("work_zone: no lane drop ahead of the ego")
        elif kind == "take_exit" and not any(
            abs(r.position_m - params["exit_x_m"]) < 1e-6 and r.position_m > ego.x_m for r in spec.road.off_ramps
        ):
            raise ValueError("take_exit: no matching off-ramp ahead of the ego")
        elif kind == "ramp_merge" and (not main or not any(r.position_m + r.accel_lane_m > ego.x_m for r in spec.road.on_ramps)):
            raise ValueError("ramp_merge: needs a main-road ego with an on-ramp ahead")
        elif kind == "ego_on_ramp_merge" and ego.lane_kind not in ("ramp", "acceleration"):
            raise ValueError("ego_on_ramp_merge: the ego must start on the on-ramp")


def mirror(case: Mapping[str, Any]) -> dict[str, Any] | None:
    """Left/right mirror of a mirrorable template's case, or ``None`` if the template is not
    mirrorable or the mirrored case is impossible."""
    template = TEMPLATES.get(case.get("generation", {}).get("template", ""))
    if template is None or not template.mirrorable:
        return None
    out = copy.deepcopy(dict(case))
    spec = out["scenario_spec"]
    spec["ego"]["lane_from_left"] = LANES - 1 - int(spec["ego"]["lane_from_left"])
    for drop in spec["road"].get("lane_drops", ()):
        drop["lane_from_left"] = LANES - 1 - int(drop["lane_from_left"])
    for motif in spec["motifs"]:
        if "side" in motif.get("params", {}):
            motif["params"]["side"] = SIDE_SWAP[motif["params"]["side"]]
    out["generation"]["mirrored"] = True
    try:
        validate_case(out)
    except ValueError:
        return None
    return out


def accept(case: Mapping[str, Any]) -> AcceptanceResult:
    """Run the oracle as the policy on ``case`` and apply the suite's acceptance rule."""
    record = run_episode(case, "oracle")
    stress = case.get("generation", {}).get("suite") == "stress_v3"
    if not record.success:
        reason = "oracle_crashed" if record.crashed else "objective_not_reached"
        return AcceptanceResult(False, reason, False, record.critical_while_active)
    if stress and record.critical_while_active < 1:
        return AcceptanceResult(False, "no_critical_decision", True, 0)
    return AcceptanceResult(True, "accepted", True, record.critical_while_active)


def _scenario_sha(case: Mapping[str, Any]) -> str:
    blob = json.dumps({"seed": case["seed"], "scenario_spec": case["scenario_spec"]}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _expand(base: Mapping[str, Any], seeds: list[int]) -> list[dict[str, Any]]:
    cases = []
    for seed in seeds:
        case = copy.deepcopy(dict(base))
        case["seed"] = seed
        case["scenario_spec"]["traffic"]["traffic_seed"] = seed
        cases.append(case)
    return cases


def _params(case: Mapping[str, Any]) -> dict[str, Any]:
    spec = copy.deepcopy(case["scenario_spec"])
    spec["traffic"].pop("traffic_seed", None)
    return spec


def _generate_template(
    template: Template, rng: np.random.Generator, *, instances: int, traffic_seeds: int, budget: int,
    accept_fn: Callable[[Mapping[str, Any]], AcceptanceResult],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: list[list[dict[str, Any]]] = []
    attempts, reasons = 0, Counter()
    while sum(len(g) for g in groups) < instances:
        if attempts >= budget:  # reported, not raised: the suite raises once every template ran
            accepted = sum(len(g) for g in groups)
            return [], {"attempts": attempts, "accepted": accepted, "rate": accepted / attempts if attempts else 0.0,
                        "reasons": dict(sorted(reasons.items())), "exhausted": True}
        attempts += 1
        base = sample_instance(template, rng)
        variants = [base]
        if template.mirrorable and instances - sum(len(g) for g in groups) >= 2:
            mirrored = mirror(base)
            if mirrored is None:
                reasons["mirror_impossible"] += 1
                continue
            variants.append(mirrored)
        seeds = [int(rng.integers(1, 2**31 - 1)) for _ in range(traffic_seeds)]
        expanded = [_expand(v, seeds) for v in variants]
        results = [accept_fn(c) for cases in expanded for c in cases]
        reasons.update(r.reason for r in results)
        if all(r.accepted for r in results):
            groups.append(expanded)
    out: list[dict[str, Any]] = []
    for instance, group in enumerate(groups):  # a mirror shares its base's instance index
        for cases in group:
            for k, case in enumerate(cases):
                mirrored = case["generation"]["mirrored"]
                case["case_id"] = f"{template.name}_{instance:02d}{'m' if mirrored else ''}_s{k}"
                case["generation"].update({"instance": instance, "traffic_seed_index": k, "params": _params(case)})
                out.append(case)
    meta = {"attempts": attempts, "accepted": instances, "rate": instances / attempts if attempts else 0.0,
            "reasons": dict(sorted(reasons.items())), "exhausted": False}
    return out, meta


def _template_fingerprint(template: Template) -> str:
    """Hash of a template's definition, including its sampler's source, for the job cache key."""
    parts = []
    for f in fields(template):
        value = getattr(template, f.name)
        parts.append(f"{f.name}={inspect.getsource(value) if callable(value) else repr(value)}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=1)
def _code_fingerprint() -> str:
    """Hash of every source file of the ``dilu.traffic`` package: a cached template result is
    stale once motif, oracle, treadmill or episode code changes, not only its template."""
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _job_key(job: tuple[Any, ...]) -> dict[str, Any]:
    name, index, generator_seed, instances, traffic_seeds, budget, accept_fn = job[:7]
    return {
        "template": name, "index": index, "generator_seed": generator_seed, "instances": instances,
        "traffic_seeds": traffic_seeds, "budget": budget,
        "accept_fn": f"{accept_fn.__module__}.{accept_fn.__qualname__}",
        "template_sha256": _template_fingerprint(TEMPLATES[name]),
        "code_sha256": _code_fingerprint(),
    }


def _template_job(job: tuple[Any, ...]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One template's generation. With a cache directory, a finished result is written to
    ``<cache_dir>/<template>.json`` and reused by a later run with the same job key, so a crashed
    or interrupted run resumes instead of starting over."""
    name, index, generator_seed, instances, traffic_seeds, budget, accept_fn, cache_dir = job
    cache = Path(cache_dir) / f"{name}.json" if cache_dir is not None else None
    key = _job_key(job)
    if cache is not None and cache.exists():
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if stored.get("key") == key:
            return stored["cases"], stored["meta"]
    rng = np.random.default_rng([generator_seed, index])
    out, meta = _generate_template(
        TEMPLATES[name], rng, instances=instances, traffic_seeds=traffic_seeds, budget=budget, accept_fn=accept_fn
    )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": key, "cases": out, "meta": meta}), encoding="utf-8")
        tmp.replace(cache)  # atomic: a crash never leaves a half-written cache entry
    return out, meta


def generate_suite(
    suite: str,
    *,
    generator_seed: int,
    instances: int,
    traffic_seeds: int,
    budget: int = 50,
    accept_fn: Callable[[Mapping[str, Any]], AcceptanceResult] = accept,
    map_fn: Callable[..., Iterable[Any]] = map,
    cache_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Case-set JSON for ``suite``: ``instances`` accepted instances per template (half of them
    mirrors for mirrorable templates), each with ``traffic_seeds`` traffic seeds. Each template
    draws from its own stream seeded by (generator_seed, template index) and ``map_fn`` maps the
    per-template jobs (builtin ``map`` or a process pool's ``map``), so the result does not depend
    on it. Every template runs before a budget exhaustion is raised as ``GenerationError``
    (carrying all templates' acceptance metadata); ``cache_dir`` makes a run resumable."""
    if suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}; expected one of {SUITES}.")
    names = sorted(name for name, t in TEMPLATES.items() if t.suite == suite)
    cases: list[dict[str, Any]] = []
    acceptance: dict[str, Any] = {}
    jobs = [
        (name, index, generator_seed, instances, traffic_seeds, budget, accept_fn, cache_dir)
        for index, name in enumerate(names)
    ]
    for name, (out, meta) in zip(names, map_fn(_template_job, jobs)):
        cases += out
        acceptance[name] = meta
        logger.info("%s: %d/%d accepted", name, meta["accepted"], meta["attempts"])
    exhausted = [name for name in names if acceptance[name]["exhausted"]]
    if exhausted:
        raise GenerationError(exhausted[0], acceptance[exhausted[0]]["attempts"], acceptance)
    shas = [_scenario_sha(c) for c in cases]
    if len(set(shas)) != len(shas):
        raise RuntimeError("generator produced duplicate cases")  # G1 guard
    time_limit = TEMPLATES[names[0]].time_limit_sec
    return {
        "benchmark_name": f"dilu_highway_{suite}",
        "version": "3.0-pre",
        "description": f"Traffic V3 {suite} suite (generated, pre-calibration parameter set).",
        "target_env_id": "highway-fast-v0",
        "scenario_family": "highway",
        "defaults": {"time_limit_sec": time_limit, "env_overrides": copy.deepcopy(ENV_CONFIG_MAP["highway-fast-v0"])},
        "cases": cases,
        "generator": {
            "suite": suite,
            "generator_seed": generator_seed,
            "instances_per_template": instances,
            "traffic_seeds": traffic_seeds,
            "budget": budget,
            "calibration": "pre-calibration",
            "acceptance": acceptance,
        },
    }


__all__ = [
    "SUITES",
    "TEMPLATES",
    "AcceptanceResult",
    "GenerationError",
    "accept",
    "generate_suite",
    "mirror",
    "sample_instance",
    "validate_case",
]

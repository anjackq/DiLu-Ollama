from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dilu.runtime.campaign import SmokeCampaign
from dilu.runtime.campaign_schedule import (
    build_smoke_schedule,
    parse_stage_selection,
)
from dilu.runtime.path_utils import read_json_object_strict
from dilu.runtime.smoke_gates import (
    DEFAULT_MODEL_REQUESTS,
    build_s0_preflight,
    collect_git_source_state,
    collect_static_environment,
    ensure_s0_artifact_targets_absent,
    write_s0_artifacts,
)
from dilu.runtime.smoke_stage_plans import build_behavioral_stage_plan


ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan or initialize the staged Stress V3 smoke campaign."
    )
    parser.add_argument("--stage", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--campaign-id", default="stress_v3_smoke")
    parser.add_argument("--science-lock", type=Path)
    parser.add_argument("--runtime-lock", type=Path)
    parser.add_argument(
        "--protocol-constants",
        type=Path,
        default=ROOT / "configs" / "iclr2027" / "protocol_constants.yaml",
    )
    parser.add_argument(
        "--trace-schema",
        type=Path,
        default=ROOT / "schemas" / "iclr2027" / "decision_trace.schema.json",
    )
    parser.add_argument(
        "--model-request",
        action="append",
        default=[],
        metavar="SLOT=TAG",
    )
    parser.add_argument("--ollama-version")
    parser.add_argument("--benchmark-artifact", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument(
        "--development-cases",
        type=Path,
        help=(
            "Public Stress V3 development_cases.json; preferred over the "
            "legacy --benchmark-artifact alias."
        ),
    )
    parser.add_argument(
        "--native-endpoint",
        default="http://localhost:11434/api/chat",
    )
    parser.add_argument(
        "--authorize-live-s1",
        action="store_true",
        help="Explicitly authorize the 20 live native Ollama calls in S1.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-new-version", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    stages = parse_stage_selection(args.stage)
    schedule = build_smoke_schedule()
    behavioral_plan = build_behavioral_stage_plan(schedule)
    budget = schedule.budget(stages)
    items = schedule.items_for(stages)
    print(f"stages={','.join(stages)}")
    print(f"direct_model_calls={budget.direct_model_calls}")
    print(f"llm_simulator_episodes={budget.llm_simulator_episodes}")
    print(f"non_llm_simulator_episodes={budget.non_llm_simulator_episodes}")
    print(f"total_simulator_episodes={budget.total_simulator_episodes}")
    print("sealed_test_episodes=0")
    print(f"planned_work_items={len(items)}")
    print(f"schedule_sha256={schedule.schedule_sha256()}")
    if any(stage in stages for stage in ("S2", "S3", "S3R", "S4")):
        _print_behavioral_denominators(behavioral_plan)
    if args.dry_run:
        print("DRY-RUN: no artifacts, model calls, or simulator episodes were created.")
        return 0
    if "S1" in stages and not args.authorize_live_s1:
        parser.error("live S1 requires the explicit --authorize-live-s1 flag")
    if stages == ("S0",):
        if args.science_lock is None:
            raise ValueError("Non-dry S0 requires --science-lock.")
        protocol_constants = _load_protocol_constants(args.protocol_constants)
        model_requests = _parse_model_requests(args.model_request)
        bundle = build_s0_preflight(
            science_lock=read_json_object_strict(
                args.science_lock,
                artifact_name="Scientific protocol lock",
            ),
            protocol_constants=protocol_constants,
            model_requests=model_requests,
            source_state=collect_git_source_state(ROOT),
            environment=collect_static_environment(ollama_version=args.ollama_version),
            trace_schema_path=args.trace_schema,
        )
        if not bundle.passed:
            raise ValueError("S0 preflight is blocked; campaign was not initialized.")
        ensure_s0_artifact_targets_absent(args.root)
        campaign = SmokeCampaign.open(
            args.root,
            campaign_id=args.campaign_id,
            schedule=schedule,
            resume=args.resume,
            force_new_version=args.force_new_version,
        )
        artifacts = write_s0_artifacts(bundle, args.root)
        print(
            f"S0 PASS artifacts={len(artifacts)} checkpoint={campaign.checkpoint_path.name}"
        )
        return 0
    if "S1" in stages:
        return _run_s1(args, stages, schedule)
    if "S1F" in stages:
        return _run_s1f(args, stages, schedule)
    if any(stage in stages for stage in ("S2", "S3", "S3R", "S4")):
        parser.error(
            "non-dry S2-S4 execution is not yet enabled; refusing a planned-only "
            "success status"
        )
    campaign = SmokeCampaign.open(
        args.root,
        campaign_id=args.campaign_id,
        schedule=schedule,
        resume=args.resume,
        force_new_version=args.force_new_version,
    )
    print(f"PLANNED-ONLY checkpoint={campaign.checkpoint_path.name}")
    print(
        "Execution adapters remain disabled until later smoke tasks and owner authorization."
    )
    return 0


def _run_s1(args: argparse.Namespace, stages: tuple[str, ...], schedule: Any) -> int:
    from dilu.runtime.protocol_locks import document_sha256
    from dilu.runtime.smoke_gates import collect_static_environment
    from dilu.runtime.smoke_development_selection import (
        freeze_smoke_benchmark_inputs,
        load_smoke_development_selection,
        write_smoke_development_selection,
    )
    from dilu.runtime.transport_probe import probe_config_from_protocol
    from dilu.runtime.transport_probe_runner import execute_s1_transport_stage

    if set(stages) - {"S0", "S1"}:
        raise ValueError("The S1 transport runner cannot combine behavioral stages.")
    if not args.resume:
        raise ValueError("Live S1 requires --resume from a passed S0 campaign.")
    if args.science_lock is None:
        raise ValueError("Live S1 requires --science-lock.")
    development_cases = _development_cases_path(args)
    if args.seal is None or not args.seal.is_file():
        raise ValueError("Live S1 requires an existing --seal artifact.")
    if not args.ollama_version:
        raise ValueError("Live S1 requires an explicit --ollama-version.")
    protocol_constants = _load_protocol_constants(args.protocol_constants)
    science_lock = read_json_object_strict(
        args.science_lock,
        artifact_name="Scientific protocol lock",
    )
    s0_preflight = read_json_object_strict(
        args.root / "s0_preflight.json",
        artifact_name="S0 preflight",
    )
    _verify_s1_source_state(
        s0_preflight,
        collect_git_source_state(ROOT).to_dict(),
    )
    frozen_inputs = freeze_smoke_benchmark_inputs(
        development_cases_path=development_cases,
        public_seal_path=args.seal,
        science_lock_path=args.science_lock,
        output_root=args.root,
    )
    development_cases = frozen_inputs["stress_v3_development_cases.json"]
    public_seal = frozen_inputs["STRESS_V3_SEAL.json"]
    science_lock_artifact = frozen_inputs["SCIENTIFIC_PROTOCOL_LOCK.json"]
    campaign = SmokeCampaign.open(
        args.root,
        campaign_id=args.campaign_id,
        schedule=schedule,
        resume=True,
        force_new_version=args.force_new_version,
    )
    environment = collect_static_environment(
        ollama_version=args.ollama_version
    ).to_dict()
    selection_path = args.root / "smoke_development_selection.json"
    if selection_path.exists():
        selection = load_smoke_development_selection(
            development_cases_path=development_cases,
            public_seal_path=public_seal,
            science_lock_path=science_lock_artifact,
            selection_path=selection_path,
        )
    else:
        write_smoke_development_selection(
            development_cases_path=development_cases,
            public_seal_path=public_seal,
            science_lock_path=science_lock_artifact,
            output_path=selection_path,
        )
        selection = load_smoke_development_selection(
            development_cases_path=development_cases,
            public_seal_path=public_seal,
            science_lock_path=science_lock_artifact,
            selection_path=selection_path,
        )
    outcome = execute_s1_transport_stage(
        campaign=campaign,
        science_lock=science_lock,
        s0_preflight=s0_preflight,
        protocol_constants=protocol_constants,
        benchmark_sha256=document_sha256(
            read_json_object_strict(
                development_cases,
                artifact_name="Stress V3 development cases",
            )
        ),
        environment_inventory=environment,
        config=probe_config_from_protocol(
            protocol_constants,
            native_endpoint=args.native_endpoint,
        ),
        development_selection_path=selection_path,
        development_cases_path=development_cases,
        public_seal_path=public_seal,
        science_lock_artifact_path=science_lock_artifact,
    )
    print(
        f"S1 {outcome.status.upper()} reports={len(outcome.reports)} "
        f"artifacts={len(outcome.artifacts)} "
        f"development_selection={selection['content_sha256']}"
    )
    if outcome.status != "passed":
        print("S1 is blocked; no runtime protocol lock was created.")
        return 2
    return 0


def _run_s1f(args: argparse.Namespace, stages: tuple[str, ...], schedule: Any) -> int:
    from dilu.runtime._transport_probe_artifacts import verify_s1_completion
    from dilu.runtime.fault_injection import (
        build_fault_injection_audit,
        write_fault_injection_audit,
    )
    from dilu.runtime.protocol_locks import verify_runtime_dependencies

    if stages != ("S1F",):
        raise ValueError(
            "The S1F fault-injection runner cannot combine behavioral stages."
        )
    if not args.resume:
        raise ValueError("S1F requires --resume from a passed S1 campaign.")
    if args.science_lock is None:
        raise ValueError("S1F requires --science-lock.")
    if args.runtime_lock is None:
        raise ValueError("S1F requires --runtime-lock.")

    science_lock = read_json_object_strict(
        args.science_lock,
        artifact_name="Scientific protocol lock",
    )
    runtime_lock = read_json_object_strict(
        args.runtime_lock,
        artifact_name="Runtime protocol lock",
    )
    preflight = read_json_object_strict(
        args.root / "model_preflight.json",
        artifact_name="Model preflight",
    )
    verify_runtime_dependencies(
        runtime_lock,
        science_lock=science_lock,
        preflight=preflight,
    )
    verify_s1_completion(args.root)
    campaign = SmokeCampaign.open(
        args.root,
        campaign_id=args.campaign_id,
        schedule=schedule,
        resume=True,
        force_new_version=args.force_new_version,
    )
    if campaign.pending_items(("S1",)):
        raise ValueError("S1F requires every S1 transport probe to be completed.")

    audit = build_fault_injection_audit()
    artifact = write_fault_injection_audit(
        audit,
        args.root / "fault_injection_audit.csv",
    )
    print(f"S1F PASS branches={len(audit.rows)} artifact={artifact.name}")
    return 0


def _load_protocol_constants(path: Path) -> dict[str, Any]:
    protocol_constants = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(protocol_constants, dict):
        raise ValueError("Protocol constants must be a YAML mapping.")
    return protocol_constants


def _development_cases_path(args: argparse.Namespace) -> Path:
    candidates = tuple(
        path
        for path in (args.development_cases, args.benchmark_artifact)
        if path is not None
    )
    if not candidates:
        raise ValueError("Live S1 requires an existing --development-cases artifact.")
    resolved = tuple(path.resolve(strict=True) for path in candidates)
    if len(set(resolved)) != 1:
        raise ValueError(
            "--development-cases and --benchmark-artifact must identify the same file."
        )
    if not resolved[0].is_file():
        raise ValueError("Live S1 requires a development-cases file.")
    return resolved[0]


def _verify_s1_source_state(
    s0_preflight: dict[str, Any], current_source_state: dict[str, Any]
) -> None:
    frozen = s0_preflight.get("source_state")
    if not isinstance(frozen, dict) or frozen != current_source_state:
        raise ValueError("Source state drifted between S0 and S1.")


def _parse_model_requests(values: Sequence[str]) -> dict[str, str]:
    if not values:
        return dict(DEFAULT_MODEL_REQUESTS)
    parsed: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("Model requests must use SLOT=TAG syntax.")
        slot, tag = value.split("=", 1)
        if slot in parsed:
            raise ValueError(f"Duplicate model request slot: {slot}")
        parsed[slot] = tag
    return parsed


def _print_behavioral_denominators(plan: Any) -> None:
    print(f"s2_factorial_episodes={len(plan.s2)}")
    print("s2_development_pairs=4")
    print(f"s3_cross_family_episodes={len(plan.s3)}")
    print("s3_development_pairs=1")
    print(f"s3r_direct_replays={len(plan.s3r)}")
    print("s3r_annotation_items=192")
    print("s3r_determinism_groups=64")
    print(f"s4_repeatability_episodes={len(plan.s4)}")
    print("s4_annotation_items=48")
    print("s4_behavior_groups=16")
    print("s4_latency_groups=4")


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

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


ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan or initialize the staged Stress V3 smoke campaign."
    )
    parser.add_argument("--stage", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--campaign-id", default="stress_v3_smoke")
    parser.add_argument("--science-lock", type=Path)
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
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-new-version", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stages = parse_stage_selection(args.stage)
    schedule = build_smoke_schedule()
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
    if args.dry_run:
        print("DRY-RUN: no artifacts, model calls, or simulator episodes were created.")
        return 0
    if stages == ("S0",):
        if args.science_lock is None:
            raise ValueError("Non-dry S0 requires --science-lock.")
        protocol_constants = yaml.safe_load(
            args.protocol_constants.read_text(encoding="utf-8")
        )
        if not isinstance(protocol_constants, dict):
            raise ValueError("Protocol constants must be a YAML mapping.")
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


if __name__ == "__main__":
    raise SystemExit(main())

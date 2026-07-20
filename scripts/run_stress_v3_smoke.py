from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dilu.runtime.campaign import SmokeCampaign
from dilu.runtime.campaign_schedule import (
    build_smoke_schedule,
    parse_stage_selection,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan or initialize the staged Stress V3 smoke campaign."
    )
    parser.add_argument("--stage", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--campaign-id", default="stress_v3_smoke")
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


if __name__ == "__main__":
    raise SystemExit(main())

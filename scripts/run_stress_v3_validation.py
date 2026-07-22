from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dilu.runtime import load_runtime_config, resolve_simulation_env_bundle
from dilu.runtime.path_utils import read_json_object_strict
from dilu.runtime.protocol_locks import document_sha256
from dilu.runtime.smoke_gates import collect_git_source_state
from dilu.runtime.stress_v3.sealing import (
    assert_private_root_ignored,
    load_candidate_pairs,
)
from dilu.runtime.stress_v3.validation_authorization import (
    verify_candidate_authorization,
)
from dilu.runtime.stress_v3.validation_campaign import (
    build_candidate_campaign_plan,
    candidate_plan_document,
    candidate_runtime_binding_document,
)
from dilu.runtime.stress_v3.validation_execution import (
    open_and_run_candidate_campaign,
)
from dilu.runtime.stress_v3.validation_finalize import (
    finalize_candidate_campaign,
)


ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan or execute fail-closed Stress V3 non-LLM validation."
    )
    parser.add_argument("--phase", choices=("candidate", "shortcut"), required=True)
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--science-lock", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--authorize-live-non-llm-validation",
        action="store_true",
        help="Explicitly authorize the selected non-LLM simulator budget.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.phase == "shortcut":
        if args.selection is None:
            parser.error("shortcut phase requires an immutable --selection artifact")
        parser.error(
            "shortcut execution remains gated on completed candidate validation"
        )
    pairs = load_candidate_pairs(args.candidate_bundle)
    science_lock = read_json_object_strict(
        args.science_lock,
        artifact_name="Scientific protocol lock",
    )
    plan = build_candidate_campaign_plan(
        pairs=pairs,
        science_lock=science_lock,
    )
    document = candidate_plan_document(plan)
    for field in (
        "candidate_pairs",
        "candidate_cases",
        "candidate_episodes",
        "downstream_shortcut_episodes",
        "schedule_sha256",
        "science_lock_sha256",
        "candidate_bundle_sha256",
        "runtime_adapter_version",
    ):
        print(f"{field}={document[field]}")
    if args.dry_run:
        print("DRY-RUN: no artifacts or simulator episodes were created.")
        return 0
    if args.authorization is None or not args.authorize_live_non_llm_validation:
        parser.error(
            "live candidate validation requires an authorization artifact and "
            "--authorize-live-non-llm-validation"
        )
    if args.config is None:
        parser.error("live candidate validation requires --config")
    try:
        config = load_runtime_config(str(args.config))
        env_bundle = resolve_simulation_env_bundle(
            config,
            show_trajectories=False,
            render_agent=False,
            env_id_override="highway-fast-v0",
            require_discrete_meta_action=True,
        )
        env_type = str(env_bundle["env_id"])
        env_config_map = env_bundle["env_config_map"]
        runtime_binding = candidate_runtime_binding_document(
            config=config,
            env_type=env_type,
            env_config_map=env_config_map,
        )
        source_state_sha256 = document_sha256(collect_git_source_state(ROOT).to_dict())
        authorization = read_json_object_strict(
            args.authorization,
            artifact_name="Candidate validation authorization",
        )
        verify_candidate_authorization(
            authorization,
            plan=plan,
            source_state_sha256=source_state_sha256,
            runtime_binding_sha256=str(runtime_binding["content_sha256"]),
        )
        assert_private_root_ignored(args.root, repo_root=ROOT)
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    # Importing the Gym-backed runner is deliberately deferred until every
    # authorization, source, runtime, and private-output gate has passed.
    from evaluate_non_llm_baselines import run_baseline_episode

    completed, store = open_and_run_candidate_campaign(
        plan=plan,
        authorization=authorization,
        source_state_sha256=source_state_sha256,
        runtime_binding=runtime_binding,
        root=args.root,
        resume=bool(args.resume),
        private_root_checker=lambda path: assert_private_root_ignored(
            path, repo_root=ROOT
        ),
        config=config,
        env_config_map=env_config_map,
        env_type=env_type,
        episode_runner=run_baseline_episode,
    )
    print(f"completed_this_invocation={completed}")
    print(f"completed_total={len(store.completed_work_ids)}")
    print(f"pending_total={len(store.pending_items())}")
    if not store.pending_items():
        selection = finalize_candidate_campaign(plan=plan, store=store)
        print(f"candidate_selection_valid={str(selection.valid).lower()}")
        print(f"selected_pairs={len(selection.selected_pair_ids)}")
        if not selection.valid:
            print("Candidate selection failed closed; shortcut execution is blocked.")
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

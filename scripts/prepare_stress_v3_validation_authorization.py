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
    prepare_candidate_authorization_artifact,
)
from dilu.runtime.stress_v3.validation_campaign import (
    build_candidate_campaign_plan,
    candidate_runtime_binding_document,
)


ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare a source- and runtime-bound Stress V3 authorization."
    )
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--science-lock", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--authorization-id", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    pairs = load_candidate_pairs(args.candidate_bundle)
    science_lock = read_json_object_strict(
        args.science_lock,
        artifact_name="Scientific protocol lock",
    )
    plan = build_candidate_campaign_plan(pairs=pairs, science_lock=science_lock)
    config = load_runtime_config(str(args.config))
    env_bundle = resolve_simulation_env_bundle(
        config,
        show_trajectories=False,
        render_agent=False,
        env_id_override="highway-fast-v0",
        require_discrete_meta_action=True,
    )
    env_type = str(env_bundle["env_id"])
    runtime_binding = candidate_runtime_binding_document(
        config=config,
        env_type=env_type,
        env_config_map=env_bundle["env_config_map"],
    )
    source_state_sha256 = document_sha256(collect_git_source_state(ROOT).to_dict())
    authorization = prepare_candidate_authorization_artifact(
        output=args.output,
        plan=plan,
        source_state_sha256=source_state_sha256,
        runtime_binding_sha256=str(runtime_binding["content_sha256"]),
        authorization_id=args.authorization_id,
        private_root_checker=lambda path: assert_private_root_ignored(
            path, repo_root=ROOT
        ),
    )
    print(f"authorization={args.output.resolve(strict=False)}")
    print(f"source_state_sha256={source_state_sha256}")
    print(f"runtime_binding_sha256={runtime_binding['content_sha256']}")
    print(f"authorization_sha256={authorization['content_sha256']}")
    print("No simulator episode was executed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

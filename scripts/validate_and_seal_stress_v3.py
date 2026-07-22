from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dilu.runtime.path_utils import read_json_object_strict
from dilu.runtime.protocol_locks import document_sha256, verify_lock_document
from dilu.runtime.stress_v3.sealing import (
    assert_private_root_ignored,
    build_stress_v3_seal_bundle,
    load_candidate_pairs,
    verify_seal_outputs,
    write_seal_bundle,
)
from dilu.runtime.stress_v3.validation import (
    CandidateValidationOutcome,
    ShortcutMatrixOutcome,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and seal a complete Stress V3 candidate campaign.",
    )
    parser.add_argument("--candidate-bundle", type=Path, required=True)
    parser.add_argument("--candidate-outcomes", type=Path, required=True)
    parser.add_argument("--candidate-trajectories", type=Path, required=True)
    parser.add_argument("--shortcut-outcomes", type=Path, required=True)
    parser.add_argument("--shortcut-trajectories", type=Path, required=True)
    parser.add_argument("--science-lock", type=Path, required=True)
    parser.add_argument("--benchmark-version", required=True)
    parser.add_argument("--private-output-root", type=Path, required=True)
    parser.add_argument("--audit-output-root", type=Path, required=True)
    parser.add_argument("--public-output", type=Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute every artifact and compare it with existing outputs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        science_lock = verify_lock_document(args.science_lock)
        raise ValueError(
            "Final Stress V3 sealing remains blocked until shortcut campaign "
            "provenance and authorization are implemented."
        )
        assert_private_root_ignored(
            args.private_output_root,
            repo_root=args.repo_root,
        )
        pairs = load_candidate_pairs(args.candidate_bundle)
        candidate_outcomes = _candidate_outcomes(args.candidate_outcomes)
        candidate_trajectories = _candidate_trajectories(args.candidate_trajectories)
        shortcut_outcomes = _shortcut_outcomes(args.shortcut_outcomes)
        shortcut_trajectories = _shortcut_trajectories(args.shortcut_trajectories)
        roots = {
            "private_output_root": args.private_output_root,
            "audit_output_root": args.audit_output_root,
            "public_output_root": args.public_output,
        }
        if args.verify:
            verify_seal_outputs(
                pairs=pairs,
                candidate_outcomes=candidate_outcomes,
                candidate_trajectories=candidate_trajectories,
                shortcut_outcomes=shortcut_outcomes,
                shortcut_trajectories=shortcut_trajectories,
                science_lock=science_lock,
                benchmark_version=args.benchmark_version,
                **roots,
            )
            status = "verified"
        else:
            bundle = build_stress_v3_seal_bundle(
                pairs=pairs,
                candidate_outcomes=candidate_outcomes,
                candidate_trajectories=candidate_trajectories,
                shortcut_outcomes=shortcut_outcomes,
                shortcut_trajectories=shortcut_trajectories,
                science_lock=science_lock,
                benchmark_version=args.benchmark_version,
            )
            write_seal_bundle(
                bundle,
                **roots,
                require_ignored_private_root=True,
                repo_root=args.repo_root,
            )
            status = "sealed"
    except (FileExistsError, OSError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "artifact_type": "stress_v3_sealing_cli_result_v1",
                "status": status,
                "benchmark_version": args.benchmark_version,
            },
            sort_keys=True,
        )
    )
    return 0


def _candidate_outcomes(path: Path) -> tuple[CandidateValidationOutcome, ...]:
    document = _typed_rows_document(
        path,
        artifact_type="stress_v3_candidate_outcomes_v2",
        field="outcomes",
    )
    return tuple(CandidateValidationOutcome(**_mapping(item)) for item in document)


def _candidate_trajectories(
    path: Path,
) -> tuple[Mapping[str, object], ...]:
    document = _typed_rows_document(
        path,
        artifact_type="stress_v3_candidate_trajectories_v2",
        field="trajectories",
    )
    return tuple(_mapping(item) for item in document)


def _shortcut_outcomes(path: Path) -> tuple[ShortcutMatrixOutcome, ...]:
    document = _typed_rows_document(
        path,
        artifact_type="stress_v3_shortcut_outcomes_v1",
        field="outcomes",
    )
    return tuple(ShortcutMatrixOutcome(**_mapping(item)) for item in document)


def _shortcut_trajectories(
    path: Path,
) -> tuple[Mapping[str, object], ...]:
    document = _typed_rows_document(
        path,
        artifact_type="stress_v3_shortcut_trajectories_v1",
        field="trajectories",
    )
    return tuple(_mapping(item) for item in document)


def _typed_rows_document(
    path: Path,
    *,
    artifact_type: str,
    field: str,
) -> list[object]:
    document = read_json_object_strict(path, artifact_name=artifact_type)
    count_field = {
        "outcomes": "outcome_count",
        "trajectories": "trajectory_count",
    }.get(field)
    if count_field is None:
        raise ValueError(f"{artifact_type} row field is unsupported.")
    bound_fields = {
        "artifact_type",
        "schema_version",
        field,
        "schedule_sha256",
        "campaign_provenance",
        count_field,
        "content_sha256",
    }
    document_fields = frozenset(document)
    if document_fields != frozenset(bound_fields):
        raise ValueError(f"{artifact_type} fields drifted from the bound schema.")
    if document["artifact_type"] != artifact_type or document["schema_version"] != 2:
        raise ValueError(f"{artifact_type} identity drifted.")
    rows = document[field]
    if not isinstance(rows, list):
        raise ValueError(f"{artifact_type} requires a row list.")
    schedule_sha256 = document["schedule_sha256"]
    if (
        not isinstance(schedule_sha256, str)
        or not schedule_sha256.startswith("sha256:")
        or len(schedule_sha256) != 71
    ):
        raise ValueError(f"{artifact_type} schedule binding is invalid.")
    supplied_hash = document["content_sha256"]
    body = {key: value for key, value in document.items() if key != "content_sha256"}
    if supplied_hash != document_sha256(body):
        raise ValueError(f"{artifact_type} content hash did not verify.")
    if document[count_field] != len(rows):
        raise ValueError(f"{artifact_type} row count drifted.")
    provenance = document["campaign_provenance"]
    required_provenance = {
        "campaign_manifest_sha256",
        "authorization_sha256",
        "source_state_sha256",
        "runtime_binding_sha256",
        "schedule_sha256",
        "invocation_completion_sha256s",
        "invocation_ledger_sha256",
    }
    if (
        not isinstance(provenance, Mapping)
        or set(provenance) != required_provenance
        or provenance["schedule_sha256"] != schedule_sha256
    ):
        raise ValueError(f"{artifact_type} campaign provenance drifted.")
    return rows


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("Stress V3 input row must be a mapping.")
    return dict(value)


if __name__ == "__main__":
    raise SystemExit(main())

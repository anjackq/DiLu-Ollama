from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dilu.runtime.path_utils import read_json_object_strict
from dilu.runtime.stress_v3.sealing import (
    open_sealed_cases,
    package_reviewer_artifacts,
    private_leak_tokens,
    verify_public_seal,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a development-only Stress V3 reviewer package.",
    )
    parser.add_argument("--development-cases", type=Path, required=True)
    parser.add_argument("--public-seal", type=Path, required=True)
    parser.add_argument("--private-cases", type=Path, required=True)
    parser.add_argument("--protocol-frozen", type=Path, required=True)
    parser.add_argument("--access-log", type=Path, required=True)
    parser.add_argument("--reader-id", required=True)
    parser.add_argument("--access-timestamp-utc", required=True)
    parser.add_argument("--schema", type=Path, action="append", default=[])
    parser.add_argument("--documentation", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        development = read_json_object_strict(
            args.development_cases,
            artifact_name="Stress V3 development cases",
        )
        public_seal = verify_public_seal(
            read_json_object_strict(
                args.public_seal,
                artifact_name="Public Stress V3 seal",
            )
        )
        frozen = read_json_object_strict(
            args.protocol_frozen,
            artifact_name="Frozen protocol",
        )
        sealed = open_sealed_cases(
            private_path=args.private_cases,
            public_seal=public_seal,
            frozen_protocol=frozen,
            access_log_path=args.access_log,
            reader_id=args.reader_id,
            purpose="reviewer_package_scan",
            access_timestamp_utc=args.access_timestamp_utc,
        )
        artifacts = _artifact_allowlist(args)
        package_reviewer_artifacts(
            output_path=args.output,
            artifacts=artifacts,
            private_tokens=private_leak_tokens(sealed, development),
        )
    except (FileExistsError, OSError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "artifact_type": "stress_v3_reviewer_package_result_v1",
                "status": "packaged",
                "output": args.output.name,
            },
            sort_keys=True,
        )
    )
    return 0


def _artifact_allowlist(args: argparse.Namespace) -> dict[str, Path]:
    artifacts = {
        "development_cases.json": args.development_cases,
        "STRESS_V3_SEAL.json": args.public_seal,
    }
    for source in args.schema:
        _insert_unique(artifacts, f"schemas/{source.name}", source)
    for source in args.documentation:
        _insert_unique(artifacts, f"docs/{source.name}", source)
    return artifacts


def _insert_unique(
    artifacts: dict[str, Path],
    archive_name: str,
    source: Path,
) -> None:
    if archive_name in artifacts:
        raise ValueError(f"Duplicate reviewer artifact name: {archive_name}")
    artifacts[archive_name] = source


if __name__ == "__main__":
    raise SystemExit(main())

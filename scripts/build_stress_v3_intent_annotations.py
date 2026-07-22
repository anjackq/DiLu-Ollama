from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dilu.runtime.path_utils import read_json_object_strict
from dilu.runtime.stress_v3.intent_annotation import (
    ANNOTATION_PURPOSE_COUNTS,
    annotation_manifest_path,
    build_blinded_annotation_batch,
    ingest_blinded_annotations,
    verify_annotation_result,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and verify blinded Stress V3 intent annotations."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export")
    _add_purpose(export)
    export.add_argument("--responses", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--blinding-key-file", type=Path)

    ingest = subparsers.add_parser("ingest")
    _add_purpose(ingest)
    ingest.add_argument("--batch", type=Path, required=True)
    ingest.add_argument("--annotator-a", type=Path, required=True)
    ingest.add_argument("--annotator-b", type=Path, required=True)
    ingest.add_argument("--adjudication", type=Path, required=True)
    ingest.add_argument("--output", type=Path, required=True)

    verify = subparsers.add_parser("verify")
    _add_purpose(verify)
    verify.add_argument("--batch", type=Path, required=True)
    verify.add_argument("--final-labels", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = _run(args)
    except (FileExistsError, OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, sort_keys=True))
    return 0


def _run(args: argparse.Namespace) -> dict[str, object]:
    if args.command == "export":
        return _export(args)
    if args.command == "ingest":
        return _ingest(args)
    if args.command == "verify":
        return _verify(args)
    raise ValueError(f"Unsupported annotation command: {args.command}")


def _export(args: argparse.Namespace) -> dict[str, object]:
    output = args.output.resolve(strict=False)
    manifest_path = annotation_manifest_path(output)
    _require_new_paths(output, manifest_path)
    key = args.blinding_key_file.read_bytes() if args.blinding_key_file else None
    batch = build_blinded_annotation_batch(
        _object_rows(args.responses),
        purpose=args.purpose,
        blinding_key=key,
    )
    _write_jsonl_new(output, batch.public_rows)
    try:
        _write_json_new(manifest_path, batch.private_manifest)
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return {
        "artifact_type": "stress_v3_annotation_export_result_v1",
        "status": "exported",
        "item_count": len(batch.public_rows),
        "batch_sha256": batch.batch_sha256,
        "output": output.name,
        "private_manifest": manifest_path.name,
    }


def _ingest(args: argparse.Namespace) -> dict[str, object]:
    if args.annotator_a.resolve() == args.annotator_b.resolve():
        raise ValueError("Two independent annotator files are required.")
    output = args.output.resolve(strict=False)
    _require_new_paths(output)
    batch_rows = _object_rows(args.batch)
    manifest = read_json_object_strict(
        annotation_manifest_path(args.batch),
        artifact_name="Private Stress V3 annotation manifest",
    )
    result = ingest_blinded_annotations(
        batch_rows,
        manifest,
        _object_rows(args.annotator_a),
        _object_rows(args.annotator_b),
        _object_rows(args.adjudication),
        purpose=args.purpose,
    )
    _write_jsonl_new(output, result.final_rows)
    return {
        "artifact_type": "stress_v3_annotation_ingest_result_v1",
        "status": "ingested",
        "item_count": len(result.final_rows),
        "batch_sha256": result.coverage["batch_sha256"],
        "raw_agreement": result.coverage["raw_agreement"],
        "cohens_kappa": result.coverage["cohens_kappa"],
        "disagreement_count": result.coverage["disagreement_count"],
        "output": output.name,
    }


def _verify(args: argparse.Namespace) -> dict[str, object]:
    output = args.output.resolve(strict=False)
    _require_new_paths(output)
    coverage = verify_annotation_result(
        _object_rows(args.batch),
        read_json_object_strict(
            annotation_manifest_path(args.batch),
            artifact_name="Private Stress V3 annotation manifest",
        ),
        _object_rows(args.final_labels),
        purpose=args.purpose,
    )
    _write_json_new(output, coverage)
    return coverage


def _object_rows(path: Path) -> list[Mapping[str, object]]:
    rows: list[object] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(
                    json.loads(
                        line,
                        object_pairs_hook=_reject_duplicate_fields,
                        parse_constant=_reject_nonfinite,
                    )
                )
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSONL record at line {line_number}: {path}"
                ) from error
    if any(not isinstance(row, Mapping) for row in rows):
        raise ValueError(f"JSONL artifact must contain objects only: {path}")
    return rows


def _write_jsonl_new(
    path: Path,
    rows: Sequence[Mapping[str, object]],
) -> None:
    encoded = b"".join(
        json.dumps(
            row,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
        for row in rows
    )
    _write_bytes_new(path, encoded)


def _write_json_new(path: Path, document: Mapping[str, object]) -> None:
    encoded = (
        json.dumps(
            document,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    _write_bytes_new(path, encoded)


def _write_bytes_new(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    descriptor: int | None = None
    try:
        descriptor = os.open(path, flags, 0o600)
        offset = 0
        while offset < len(content):
            written = os.write(descriptor, content[offset:])
            if written <= 0:
                raise OSError(
                    f"Partial annotation artifact write: {offset}/{len(content)}"
                )
            offset += written
        os.fsync(descriptor)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _require_new_paths(*paths: Path) -> None:
    if any(path.exists() for path in paths):
        raise FileExistsError(
            "Stress V3 annotation workflow refuses to overwrite artifacts."
        )


def _add_purpose(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--purpose",
        choices=tuple(ANNOTATION_PURPOSE_COUNTS),
        required=True,
    )


def _reject_duplicate_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSONL record contains duplicate field {key!r}.")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"JSONL record contains non-finite value {value!r}.")


if __name__ == "__main__":
    raise SystemExit(main())

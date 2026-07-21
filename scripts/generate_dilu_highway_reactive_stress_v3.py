from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dilu.runtime.stress_v3.generator import (
    candidate_bundle_bytes,
    generate_candidate_pairs,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate or check deterministic Stress V3 candidates."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--master-seed", type=int, default=20270713)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    first = candidate_bundle_bytes(
        generate_candidate_pairs(master_seed=args.master_seed)
    )
    second = candidate_bundle_bytes(
        generate_candidate_pairs(master_seed=args.master_seed)
    )
    if first != second:
        raise ValueError("Stress V3 regeneration was not byte-identical.")
    if args.check:
        if args.output.exists() and args.output.read_bytes() != first:
            raise ValueError("Existing candidate artifact does not match regeneration.")
        print(f"CHECK PASS pairs=120 cases=240 bytes={len(first)}")
        return 0
    if args.output.exists():
        raise FileExistsError(f"Candidate artifact already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(
            f"Candidate temporary artifact already exists: {temporary}"
        )
    temporary.write_bytes(first)
    temporary.replace(args.output)
    print(f"WRITE PASS pairs=120 cases=240 output={args.output.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

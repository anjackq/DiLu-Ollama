from __future__ import annotations

import json
import re
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


_ALLOWED_SUFFIXES = {".json", ".md", ".txt"}
_IDENTITY_PATTERNS = (
    re.compile(rb"[A-Za-z]:[/\\]Users[/\\]", re.IGNORECASE),
    re.compile(rb"/(?:home|Users)/[^/\s]+/", re.IGNORECASE),
    re.compile(rb"(?:Desktop|WiCon)", re.IGNORECASE),
)


def package_reviewer_artifacts(
    *,
    output_path: Path,
    artifacts: Mapping[str, Path],
    private_tokens: Sequence[str],
) -> Path:
    if output_path.exists():
        raise FileExistsError("Reviewer package refuses to overwrite an artifact.")
    prepared = tuple(
        _prepare_artifact(archive_name, source_path, private_tokens)
        for archive_name, source_path in sorted(artifacts.items())
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_path, "x", compression=ZIP_DEFLATED) as archive:
        for archive_name, content in prepared:
            info = ZipInfo(archive_name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, content)
    return output_path


def private_leak_tokens(
    sealed_document: Mapping[str, object],
    development_document: Mapping[str, object],
) -> tuple[str, ...]:
    development_values = _parameter_values(development_document)
    tokens: set[str] = set()
    for pair in _pairs(sealed_document):
        tokens.update(
            {
                str(pair["pair_id"]),
                str(pair["pair_fingerprint"]),
                str(pair["decision_snapshot_key"]["decision_snapshot_id"]),
                str(pair["decision_snapshot_key"]["nuisance_state_hash"]),
                str(pair["decision_snapshot_key"]["shared_prefix_hash"]),
                str(pair["nuisance_state_hash"]),
                str(pair["shared_prefix_hash"]),
                str(pair["case_a"]["case_id"]),
                str(pair["case_b"]["case_id"]),
            }
        )
        for case_name in ("case_a", "case_b"):
            case = pair[case_name]
            tokens.update(
                {
                    str(case["snapshot_key"]["decision_snapshot_id"]),
                    str(case["snapshot_key"]["nuisance_state_hash"]),
                    str(case["snapshot_key"]["shared_prefix_hash"]),
                }
            )
            parameters = case["scenario_parameters"]
            for key, value in parameters.items():
                encoded = _scalar_token(value)
                if (str(key), encoded) not in development_values:
                    tokens.update(_parameter_token_variants(str(key), value))
    return tuple(sorted(token for token in tokens if token))


def _prepare_artifact(
    archive_name: str,
    source_path: Path,
    private_tokens: Sequence[str],
) -> tuple[str, bytes]:
    candidate = PurePosixPath(archive_name)
    if (
        not archive_name
        or candidate.is_absolute()
        or ".." in candidate.parts
        or candidate.as_posix() != archive_name
        or candidate.suffix.lower() not in _ALLOWED_SUFFIXES
        or "private" in archive_name.lower()
    ):
        raise ValueError("Reviewer artifact is outside the public allowlist.")
    source = source_path.resolve(strict=True)
    if not source.is_file():
        raise ValueError("Reviewer artifact source must be a regular file.")
    content = source.read_bytes()
    for token in private_tokens:
        encoded = str(token).encode("utf-8")
        if encoded and encoded in content:
            raise ValueError("Reviewer artifact contains a private Stress V3 token.")
    if any(pattern.search(content) for pattern in _IDENTITY_PATTERNS):
        raise ValueError("Reviewer artifact contains an identity or local-path token.")
    return archive_name, content


def _pairs(document: Mapping[str, object]) -> list[Mapping[str, object]]:
    values = document.get("pairs")
    if not isinstance(values, list) or not all(
        isinstance(item, Mapping) for item in values
    ):
        raise ValueError("Stress V3 pair document is malformed.")
    return values


def _parameter_values(document: Mapping[str, object]) -> set[tuple[str, str]]:
    values: set[tuple[str, str]] = set()
    for pair in _pairs(document):
        for case_name in ("case_a", "case_b"):
            parameters = pair[case_name]["scenario_parameters"]
            values.update(
                (str(key), _scalar_token(item)) for key, item in parameters.items()
            )
    return values


def _scalar_token(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _parameter_token_variants(key: str, value: object) -> tuple[str, ...]:
    encoded_key = json.dumps(key, ensure_ascii=True)
    encoded_value = _scalar_token(value)
    plain_value = str(value).lower() if isinstance(value, bool) else str(value)
    return (
        f"{encoded_key}:{encoded_value}",
        f"{encoded_key}: {encoded_value}",
        f"{key}={plain_value}",
    )


__all__ = ["package_reviewer_artifacts", "private_leak_tokens"]

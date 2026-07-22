from __future__ import annotations

from pathlib import Path
import json
from zipfile import ZipFile

import pytest

from dilu.runtime.stress_v3.sealing import (
    package_reviewer_artifacts,
    private_leak_tokens,
)
from tests.stress_v3_sealing_support import SCHEMA_PATH, sealing_fixture


def test_reviewer_package_is_allowlisted_and_excludes_private_tokens(
    tmp_path: Path,
) -> None:
    artifacts = _artifacts(tmp_path)
    output = tmp_path / "reviewer.zip"

    package_reviewer_artifacts(
        output_path=output,
        artifacts=artifacts,
        private_tokens=("sv3-private-pair", "987654321"),
    )

    with ZipFile(output) as archive:
        assert archive.namelist() == sorted(artifacts)
        assert all("private" not in name for name in archive.namelist())


def test_reviewer_package_rejects_private_content_and_identity_paths(
    tmp_path: Path,
) -> None:
    artifacts = _artifacts(tmp_path)
    artifacts["docs/README.md"].write_text(
        "leaked sv3-private-pair",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="private Stress V3 token"):
        package_reviewer_artifacts(
            output_path=tmp_path / "leaked.zip",
            artifacts=artifacts,
            private_tokens=("sv3-private-pair",),
        )

    artifacts["docs/README.md"].write_text(
        "C:/Users/WiCon/Desktop/private/source.json",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="identity or local-path"):
        package_reviewer_artifacts(
            output_path=tmp_path / "identity.zip",
            artifacts=artifacts,
            private_tokens=(),
        )


def test_real_seal_and_development_artifacts_pass_private_token_scan(
    tmp_path: Path,
) -> None:
    bundle = sealing_fixture()["bundle"]
    development = dict(bundle.development_document)
    seal = dict(bundle.public_seal)
    sources = tmp_path / "sources"
    sources.mkdir()
    development_path = sources / "development_cases.json"
    seal_path = sources / "STRESS_V3_SEAL.json"
    development_path.write_text(json.dumps(development), encoding="utf-8")
    seal_path.write_text(json.dumps(seal), encoding="utf-8")

    package_reviewer_artifacts(
        output_path=tmp_path / "reviewer.zip",
        artifacts={
            "development_cases.json": development_path,
            "STRESS_V3_SEAL.json": seal_path,
            "schemas/stress_v3_seal.schema.json": SCHEMA_PATH,
        },
        private_tokens=private_leak_tokens(
            bundle.private_sealed_document,
            bundle.development_document,
        ),
    )


def _artifacts(tmp_path: Path) -> dict[str, Path]:
    values = {
        "development_cases.json": "{}\n",
        "STRESS_V3_SEAL.json": "{}\n",
        "schemas/stress_v3_seal.schema.json": "{}\n",
        "docs/README.md": "Development-only reviewer package.\n",
    }
    artifacts: dict[str, Path] = {}
    for archive_name, content in values.items():
        path = tmp_path / "sources" / archive_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        artifacts[archive_name] = path
    return artifacts

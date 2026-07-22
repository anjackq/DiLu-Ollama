from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from typing import Iterable, Mapping

from ._smoke_stage_models import (
    GenerationDeterminismResult,
    RuntimeRepeatabilityResult,
)


def write_generation_determinism_csv(
    result: GenerationDeterminismResult,
    path: str | Path,
) -> Path:
    rows = (
        {
            "model_slot": row.model_slot,
            "condition_id": row.condition_id,
            "case_id": row.case_id,
            "response_ids": "|".join(row.response_ids),
            "syntax_statuses": "|".join(row.syntax_statuses),
            "semantic_labels": "|".join(row.semantic_labels),
            "transport_statuses": "|".join(row.transport_statuses),
            "syntax_agreement": row.syntax_agreement,
            "semantic_agreement": row.semantic_agreement,
            "request_provenance_agreement": row.request_provenance_agreement,
            "transport_ok": row.transport_ok,
            "errors_classified": row.errors_classified,
            "passed": row.passed,
        }
        for row in result.rows
    )
    return _write_csv(path, rows)


def write_runtime_repeatability_csv(
    result: RuntimeRepeatabilityResult,
    path: str | Path,
) -> Path:
    latency = {(row.model_slot, row.condition_id): row for row in result.latency_rows}
    rows = []
    for row in result.behavior_rows:
        latency_row = latency[(row.model_slot, row.condition_id)]
        rows.append(
            {
                "model_slot": row.model_slot,
                "condition_id": row.condition_id,
                "case_id": row.case_id,
                "syntax_semantic_agreement": row.syntax_semantic_agreement,
                "action_task_agreement": row.action_task_agreement,
                "drift_free": row.drift_free,
                "traces_complete": row.traces_complete,
                "transport_ok": row.transport_ok,
                "errors_classified": row.errors_classified,
                "median_latency_cv": latency_row.median_cv,
                "max_min_campaign_ratio": latency_row.max_min_ratio,
                "excluded_cold_samples": latency_row.excluded_cold_samples,
                "passed": row.passed
                and latency_row.cv_passed
                and latency_row.ratio_passed,
            }
        )
    return _write_csv(path, rows)


def _write_csv(path: str | Path, rows: Iterable[Mapping[str, object]]) -> Path:
    target = Path(path)
    materialized = list(rows)
    if not materialized:
        raise ValueError("Smoke analysis CSV cannot be empty.")
    if target.exists():
        raise FileExistsError(f"Smoke analysis artifact already exists: {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            delete=False,
            dir=target.parent,
            suffix=".tmp",
        ) as handle:
            temporary_path = handle.name
            writer = csv.DictWriter(handle, fieldnames=list(materialized[0]))
            writer.writeheader()
            writer.writerows(materialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, target)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return target


__all__ = [
    "write_generation_determinism_csv",
    "write_runtime_repeatability_csv",
]

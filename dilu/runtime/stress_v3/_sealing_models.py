from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class StressV3SealBundle:
    candidate_bundle_private_document: Mapping[str, object]
    candidate_validation_private_document: Mapping[str, object]
    shortcut_matrix_private_document: Mapping[str, object]
    development_document: Mapping[str, object]
    private_sealed_document: Mapping[str, object]
    audit_summary: Mapping[str, object]
    public_seal: Mapping[str, object]


__all__ = ["StressV3SealBundle"]

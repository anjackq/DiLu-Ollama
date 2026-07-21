from __future__ import annotations

from typing import TYPE_CHECKING

from ._schema_support import thaw_mapping

if TYPE_CHECKING:
    from .schema import CounterfactualPair


def pair_body(
    pair: "CounterfactualPair",
    *,
    artifact_type: str,
    schema_version: int,
) -> dict[str, object]:
    case_a = pair.case_a
    case_b = pair.case_b
    return {
        "artifact_type": artifact_type,
        "schema_version": schema_version,
        "pair_id": pair.pair_id,
        "template_id": pair.template_id,
        "category": pair.category,
        "intervention_field": pair.intervention_field,
        "value_a": pair.value_a,
        "value_b": pair.value_b,
        "nuisance_state_hash": pair.nuisance_state_hash,
        "shared_prefix_hash": pair.shared_prefix_hash,
        "decision_snapshot_key": pair.decision_snapshot_key.to_dict(),
        "eligible_decision_window": pair.eligible_decision_window.to_dict(),
        "valid_action_set_a": list(case_a.valid_action_ids),
        "valid_action_set_b": list(case_b.valid_action_ids),
        "valid_semantic_set_a": [item.value for item in case_a.valid_semantic_labels],
        "valid_semantic_set_b": [item.value for item in case_b.valid_semantic_labels],
        "required_events_a": list(case_a.required_event_ids),
        "required_events_b": list(case_b.required_event_ids),
        "endpoint_predicate_a": thaw_mapping(case_a.endpoint_predicate),
        "endpoint_predicate_b": thaw_mapping(case_b.endpoint_predicate),
        "case_a": case_a.to_dict(),
        "case_b": case_b.to_dict(),
    }


__all__ = ["pair_body"]

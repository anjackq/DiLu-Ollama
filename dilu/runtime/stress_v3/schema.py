from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from ..protocol_locks import document_sha256
from ._schema_support import (
    CASE_FIELDS,
    PAIR_FIELDS,
    freeze_scalar_mapping,
    mapping_differences,
    require_exact_fields,
    require_json_scalar,
    require_nonnegative_int,
    require_sha256,
    require_text,
    thaw_mapping,
    validate_actions,
    validate_enum_tuple,
    validate_text_tuple,
)
from ._schema_serialization import pair_body


PAIR_ARTIFACT_TYPE = "stress_v3_counterfactual_pair_v1"
PAIR_SCHEMA_VERSION = 1
BENCHMARK_ARTIFACT_TYPE = "stress_v3_candidate_bundle_v1"


class IntentLabel(str, Enum):
    LEFT = "LEFT"
    IDLE = "IDLE"
    RIGHT = "RIGHT"
    FASTER = "FASTER"
    SLOWER = "SLOWER"
    AMBIGUOUS = "AMBIGUOUS"
    NONE = "NONE"


@dataclass(frozen=True)
class DecisionWindow:
    start_index: int
    end_index: int

    def __post_init__(self) -> None:
        require_nonnegative_int("start_index", self.start_index)
        require_nonnegative_int("end_index", self.end_index)
        if self.end_index < self.start_index:
            raise ValueError("Decision window end must not precede its start.")

    def to_dict(self) -> dict[str, int]:
        return {"start_index": self.start_index, "end_index": self.end_index}

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "DecisionWindow":
        require_exact_fields(value, {"start_index", "end_index"}, "Decision window")
        return cls(start_index=value["start_index"], end_index=value["end_index"])


@dataclass(frozen=True)
class DecisionSnapshotKey:
    pair_id: str
    decision_snapshot_id: str
    nuisance_state_hash: str
    shared_prefix_hash: str

    def __post_init__(self) -> None:
        require_text("pair_id", self.pair_id)
        require_text("decision_snapshot_id", self.decision_snapshot_id)
        require_sha256("nuisance_state_hash", self.nuisance_state_hash)
        require_sha256("shared_prefix_hash", self.shared_prefix_hash)

    def to_dict(self) -> dict[str, str]:
        return {
            "pair_id": self.pair_id,
            "decision_snapshot_id": self.decision_snapshot_id,
            "nuisance_state_hash": self.nuisance_state_hash,
            "shared_prefix_hash": self.shared_prefix_hash,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "DecisionSnapshotKey":
        fields = {
            "pair_id",
            "decision_snapshot_id",
            "nuisance_state_hash",
            "shared_prefix_hash",
        }
        require_exact_fields(value, fields, "Decision snapshot key")
        return cls(**value)


@dataclass(frozen=True)
class CounterfactualCase:
    case_id: str
    pair_id: str
    member: str
    template_id: str
    category: str
    intervention_field: str
    intervention_value: object
    snapshot_key: DecisionSnapshotKey
    scenario_parameters: Mapping[str, object]
    valid_action_ids: tuple[int, ...]
    valid_semantic_labels: tuple[IntentLabel, ...]
    required_event_ids: tuple[str, ...]
    endpoint_predicate: Mapping[str, object]

    def __post_init__(self) -> None:
        for name in (
            "case_id",
            "pair_id",
            "template_id",
            "category",
            "intervention_field",
        ):
            require_text(name, getattr(self, name))
        if self.member not in {"A", "B"}:
            raise ValueError("Counterfactual case member must be A or B.")
        require_json_scalar("intervention_value", self.intervention_value)
        if not isinstance(self.snapshot_key, DecisionSnapshotKey):
            raise ValueError("snapshot_key must be a DecisionSnapshotKey.")
        parameters = freeze_scalar_mapping(
            self.scenario_parameters, "scenario_parameters"
        )
        predicate = freeze_scalar_mapping(self.endpoint_predicate, "endpoint_predicate")
        object.__setattr__(self, "scenario_parameters", parameters)
        object.__setattr__(self, "endpoint_predicate", predicate)
        if parameters.get(self.intervention_field) != self.intervention_value:
            raise ValueError("Scenario intervention value does not match the case.")
        validate_actions(self.valid_action_ids)
        validate_enum_tuple(
            "valid_semantic_labels",
            self.valid_semantic_labels,
            enum_type=IntentLabel,
            forbidden=frozenset((IntentLabel.AMBIGUOUS, IntentLabel.NONE)),
        )
        validate_text_tuple("required_event_ids", self.required_event_ids)
        require_text("endpoint_predicate.predicate_id", predicate.get("predicate_id"))

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "pair_id": self.pair_id,
            "member": self.member,
            "template_id": self.template_id,
            "category": self.category,
            "intervention_field": self.intervention_field,
            "intervention_value": self.intervention_value,
            "snapshot_key": self.snapshot_key.to_dict(),
            "scenario_parameters": thaw_mapping(self.scenario_parameters),
            "valid_action_ids": list(self.valid_action_ids),
            "valid_semantic_labels": [
                item.value for item in self.valid_semantic_labels
            ],
            "required_event_ids": list(self.required_event_ids),
            "endpoint_predicate": thaw_mapping(self.endpoint_predicate),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "CounterfactualCase":
        require_exact_fields(value, CASE_FIELDS, "Counterfactual case")
        return cls(
            case_id=value["case_id"],
            pair_id=value["pair_id"],
            member=value["member"],
            template_id=value["template_id"],
            category=value["category"],
            intervention_field=value["intervention_field"],
            intervention_value=value["intervention_value"],
            snapshot_key=DecisionSnapshotKey.from_mapping(value["snapshot_key"]),
            scenario_parameters=value["scenario_parameters"],
            valid_action_ids=tuple(value["valid_action_ids"]),
            valid_semantic_labels=tuple(
                IntentLabel(item) for item in value["valid_semantic_labels"]
            ),
            required_event_ids=tuple(value["required_event_ids"]),
            endpoint_predicate=value["endpoint_predicate"],
        )


@dataclass(frozen=True)
class CounterfactualPair:
    pair_id: str
    template_id: str
    category: str
    intervention_field: str
    value_a: object
    value_b: object
    nuisance_state_hash: str
    shared_prefix_hash: str
    decision_snapshot_key: DecisionSnapshotKey
    eligible_decision_window: DecisionWindow
    case_a: CounterfactualCase
    case_b: CounterfactualCase

    def __post_init__(self) -> None:
        for name in ("pair_id", "template_id", "category", "intervention_field"):
            require_text(name, getattr(self, name))
        require_json_scalar("value_a", self.value_a)
        require_json_scalar("value_b", self.value_b)
        if self.value_a == self.value_b:
            raise ValueError("Counterfactual intervention values must be distinct.")
        require_sha256("nuisance_state_hash", self.nuisance_state_hash)
        require_sha256("shared_prefix_hash", self.shared_prefix_hash)
        if not isinstance(self.decision_snapshot_key, DecisionSnapshotKey):
            raise ValueError("Pair requires a decision snapshot key.")
        if not isinstance(self.eligible_decision_window, DecisionWindow):
            raise ValueError("Pair requires an eligible decision window.")
        if not isinstance(self.case_a, CounterfactualCase) or not isinstance(
            self.case_b, CounterfactualCase
        ):
            raise ValueError("Pair cases must be CounterfactualCase values.")
        self._validate_cases()

    def _validate_cases(self) -> None:
        if self.case_a.member != "A" or self.case_b.member != "B":
            raise ValueError("Counterfactual pair requires distinct A and B members.")
        if self.case_a.case_id == self.case_b.case_id:
            raise ValueError("Counterfactual pair case IDs must be distinct.")
        common = (
            self.pair_id,
            self.template_id,
            self.category,
            self.intervention_field,
        )
        for case in (self.case_a, self.case_b):
            observed = (
                case.pair_id,
                case.template_id,
                case.category,
                case.intervention_field,
            )
            if observed != common:
                raise ValueError("Counterfactual case identity drifted from its pair.")
            if case.snapshot_key != self.decision_snapshot_key:
                raise ValueError(
                    "Counterfactual cases must share the pair snapshot key."
                )
        snapshot = self.decision_snapshot_key
        if (
            snapshot.pair_id != self.pair_id
            or snapshot.nuisance_state_hash != self.nuisance_state_hash
            or snapshot.shared_prefix_hash != self.shared_prefix_hash
        ):
            raise ValueError("Pair snapshot hashes or ownership drifted.")
        if self.case_a.intervention_value != self.value_a:
            raise ValueError("Case A intervention value drifted from its pair.")
        if self.case_b.intervention_value != self.value_b:
            raise ValueError("Case B intervention value drifted from its pair.")
        if set(self.case_a.valid_semantic_labels) & set(
            self.case_b.valid_semantic_labels
        ):
            raise ValueError("Pair semantic sets must be disjoint.")
        if set(self.case_a.valid_action_ids) & set(self.case_b.valid_action_ids):
            raise ValueError("Pair action sets must be disjoint.")
        differences = mapping_differences(
            self.case_a.scenario_parameters,
            self.case_b.scenario_parameters,
        )
        if differences != {self.intervention_field}:
            raise ValueError(
                "Pair cases must differ in exactly the declared intervention."
            )

    def pair_fingerprint(self) -> str:
        return document_sha256(
            pair_body(
                self,
                artifact_type=PAIR_ARTIFACT_TYPE,
                schema_version=PAIR_SCHEMA_VERSION,
            )
        )


def pair_document(pair: CounterfactualPair) -> dict[str, object]:
    if not isinstance(pair, CounterfactualPair):
        raise ValueError("pair must be a CounterfactualPair.")
    body = pair_body(
        pair,
        artifact_type=PAIR_ARTIFACT_TYPE,
        schema_version=PAIR_SCHEMA_VERSION,
    )
    body["pair_fingerprint"] = document_sha256(body)
    return body


def load_pair_document(value: Mapping[str, object]) -> CounterfactualPair:
    require_exact_fields(value, PAIR_FIELDS, "Counterfactual pair document")
    require_exact_fields(value["case_a"], CASE_FIELDS, "Counterfactual case")
    require_exact_fields(value["case_b"], CASE_FIELDS, "Counterfactual case")
    fingerprint = value["pair_fingerprint"]
    require_sha256("pair_fingerprint", fingerprint)
    body = {key: item for key, item in value.items() if key != "pair_fingerprint"}
    if document_sha256(body) != fingerprint:
        raise ValueError("Counterfactual pair fingerprint did not verify.")
    if (
        value["artifact_type"] != PAIR_ARTIFACT_TYPE
        or value["schema_version"] != PAIR_SCHEMA_VERSION
    ):
        raise ValueError("Counterfactual pair artifact identity drifted.")
    case_a = CounterfactualCase.from_mapping(value["case_a"])
    case_b = CounterfactualCase.from_mapping(value["case_b"])
    pair = CounterfactualPair(
        pair_id=value["pair_id"],
        template_id=value["template_id"],
        category=value["category"],
        intervention_field=value["intervention_field"],
        value_a=value["value_a"],
        value_b=value["value_b"],
        nuisance_state_hash=value["nuisance_state_hash"],
        shared_prefix_hash=value["shared_prefix_hash"],
        decision_snapshot_key=DecisionSnapshotKey.from_mapping(
            value["decision_snapshot_key"]
        ),
        eligible_decision_window=DecisionWindow.from_mapping(
            value["eligible_decision_window"]
        ),
        case_a=case_a,
        case_b=case_b,
    )
    if pair_document(pair) != dict(value):
        raise ValueError("Flattened pair fields drifted from case evidence.")
    return pair


def build_benchmark_document(
    pairs: tuple[CounterfactualPair, ...],
    *,
    benchmark_version: str,
) -> dict[str, object]:
    require_text("benchmark_version", benchmark_version)
    if not isinstance(pairs, tuple) or not pairs:
        raise ValueError("Benchmark pairs must be a non-empty immutable tuple.")
    if not all(isinstance(pair, CounterfactualPair) for pair in pairs):
        raise ValueError("Benchmark pairs contain an invalid value.")
    pair_ids = [pair.pair_id for pair in pairs]
    case_ids = [case.case_id for pair in pairs for case in (pair.case_a, pair.case_b)]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("Duplicate pair_id in benchmark bundle.")
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Duplicate case_id in benchmark bundle.")
    body: dict[str, object] = {
        "artifact_type": BENCHMARK_ARTIFACT_TYPE,
        "schema_version": 1,
        "benchmark_version": benchmark_version,
        "pair_count": len(pairs),
        "case_count": len(case_ids),
        "pairs": [pair_document(pair) for pair in pairs],
    }
    body["benchmark_fingerprint"] = document_sha256(body)
    return body


__all__ = [
    "BENCHMARK_ARTIFACT_TYPE",
    "PAIR_ARTIFACT_TYPE",
    "PAIR_SCHEMA_VERSION",
    "CounterfactualCase",
    "CounterfactualPair",
    "DecisionSnapshotKey",
    "DecisionWindow",
    "IntentLabel",
    "build_benchmark_document",
    "load_pair_document",
    "pair_document",
]

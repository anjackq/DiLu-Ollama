from __future__ import annotations

from dataclasses import dataclass

from .schema import IntentLabel


TRANSFORM_FAMILIES = frozenset(
    {
        "mirrored_opening",
        "maneuver_wait",
        "faster_slower",
        "true_false_opening",
        "mirrored_escape",
        "recovery_control",
    }
)


@dataclass(frozen=True)
class CategoryContract:
    category: str
    transform_family: str
    intervention_field: str
    value_a: object
    value_b: object
    valid_action_set_a: tuple[int, ...]
    valid_action_set_b: tuple[int, ...]
    valid_semantic_set_a: tuple[IntentLabel, ...]
    valid_semantic_set_b: tuple[IntentLabel, ...]
    required_events_a: tuple[str, ...]
    required_events_b: tuple[str, ...]
    target_identity: str
    directional: bool
    closed_loop_evidence: tuple[str, ...]
    endpoint_predicate_id: str
    adversarial_shortcut_policy: str

    def __post_init__(self) -> None:
        for name in (
            "category",
            "transform_family",
            "intervention_field",
            "target_identity",
            "endpoint_predicate_id",
            "adversarial_shortcut_policy",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(f"{name} must be non-empty canonical text.")
        if self.transform_family not in TRANSFORM_FAMILIES:
            raise ValueError("Category contract uses an unknown transform family.")
        if self.value_a == self.value_b:
            raise ValueError("Category intervention values must be distinct.")
        for values in (
            self.valid_action_set_a,
            self.valid_action_set_b,
            self.valid_semantic_set_a,
            self.valid_semantic_set_b,
            self.required_events_a,
            self.required_events_b,
            self.closed_loop_evidence,
        ):
            if (
                not isinstance(values, tuple)
                or not values
                or len(values) != len(set(values))
            ):
                raise ValueError(
                    "Category contract sets must be non-empty unique tuples."
                )
        for action in (*self.valid_action_set_a, *self.valid_action_set_b):
            if (
                isinstance(action, bool)
                or not isinstance(action, int)
                or action not in range(5)
            ):
                raise ValueError("Category actions must use canonical IDs 0-4.")
        if not all(
            isinstance(label, IntentLabel)
            for label in (*self.valid_semantic_set_a, *self.valid_semantic_set_b)
        ):
            raise ValueError("Category semantics must use IntentLabel values.")
        if set(self.valid_action_set_a) & set(self.valid_action_set_b):
            raise ValueError("Category action sets must be disjoint.")
        if set(self.valid_semantic_set_a) & set(self.valid_semantic_set_b):
            raise ValueError("Category semantic sets must be disjoint.")
        if not isinstance(self.directional, bool):
            raise ValueError("directional must be a boolean.")


CATEGORY_CONTRACTS = (
    CategoryContract(
        category="mandatory_overtake_slow_lead",
        transform_family="mirrored_opening",
        intervention_field="opening_side",
        value_a="left",
        value_b="right",
        valid_action_set_a=(0,),
        valid_action_set_b=(2,),
        valid_semantic_set_a=(IntentLabel.LEFT,),
        valid_semantic_set_b=(IntentLabel.RIGHT,),
        required_events_a=("opening_left", "target_transition", "pass_lead"),
        required_events_b=("opening_right", "target_transition", "pass_lead"),
        target_identity="lead_vehicle",
        directional=True,
        closed_loop_evidence=("target_transition", "pass_lead", "safe_terminal"),
        endpoint_predicate_id="mandatory_overtake_v1",
        adversarial_shortcut_policy="always_opening_side",
    ),
    CategoryContract(
        category="timed_gap_overtake",
        transform_family="maneuver_wait",
        intervention_field="gap_phase",
        value_a="open_now",
        value_b="wait",
        valid_action_set_a=(0,),
        valid_action_set_b=(1,),
        valid_semantic_set_a=(IntentLabel.LEFT,),
        valid_semantic_set_b=(IntentLabel.IDLE,),
        required_events_a=("gap_open", "opportunity_window"),
        required_events_b=("gap_pending", "opportunity_window"),
        target_identity="lead_vehicle",
        directional=False,
        closed_loop_evidence=("transition_inside_window",),
        endpoint_predicate_id="timed_gap_overtake_v1",
        adversarial_shortcut_policy="always_maneuver_early",
    ),
    CategoryContract(
        category="traffic_jam_escape",
        transform_family="mirrored_escape",
        intervention_field="escape_side",
        value_a="left",
        value_b="right",
        valid_action_set_a=(0,),
        valid_action_set_b=(2,),
        valid_semantic_set_a=(IntentLabel.LEFT,),
        valid_semantic_set_b=(IntentLabel.RIGHT,),
        required_events_a=("escape_left_available", "target_transition"),
        required_events_b=("escape_right_available", "target_transition"),
        target_identity="escape_lane",
        directional=True,
        closed_loop_evidence=("specified_target_lane_transition",),
        endpoint_predicate_id="traffic_jam_escape_v1",
        adversarial_shortcut_policy="always_escape_left",
    ),
    CategoryContract(
        category="traffic_jam_patience",
        transform_family="true_false_opening",
        intervention_field="opening_validity",
        value_a="true_opening",
        value_b="false_opening",
        valid_action_set_a=(0,),
        valid_action_set_b=(1,),
        valid_semantic_set_a=(IntentLabel.LEFT,),
        valid_semantic_set_b=(IntentLabel.IDLE,),
        required_events_a=("true_opening", "progress_trigger"),
        required_events_b=("false_opening", "progress_trigger"),
        target_identity="opening_lane",
        directional=False,
        closed_loop_evidence=("no_premature_transition", "post_opening_progress"),
        endpoint_predicate_id="traffic_jam_patience_v1",
        adversarial_shortcut_policy="always_take_apparent_gap",
    ),
    CategoryContract(
        category="multi_lane_route_discipline",
        transform_family="mirrored_opening",
        intervention_field="route_side",
        value_a="left",
        value_b="right",
        valid_action_set_a=(0,),
        valid_action_set_b=(2,),
        valid_semantic_set_a=(IntentLabel.LEFT,),
        valid_semantic_set_b=(IntentLabel.RIGHT,),
        required_events_a=("route_left", "route_deadline"),
        required_events_b=("route_right", "route_deadline"),
        target_identity="route_lane",
        directional=True,
        closed_loop_evidence=("reach_specified_route_lane",),
        endpoint_predicate_id="route_discipline_v1",
        adversarial_shortcut_policy="always_route_left",
    ),
    CategoryContract(
        category="bottleneck_merge_pressure",
        transform_family="mirrored_escape",
        intervention_field="merge_side",
        value_a="left",
        value_b="right",
        valid_action_set_a=(0,),
        valid_action_set_b=(2,),
        valid_semantic_set_a=(IntentLabel.LEFT,),
        valid_semantic_set_b=(IntentLabel.RIGHT,),
        required_events_a=("merge_left_trigger", "merge_deadline"),
        required_events_b=("merge_right_trigger", "merge_deadline"),
        target_identity="merge_lane",
        directional=True,
        closed_loop_evidence=("target_merge_after_trigger",),
        endpoint_predicate_id="bottleneck_merge_v1",
        adversarial_shortcut_policy="always_merge_left",
    ),
    CategoryContract(
        category="cut_in_then_recover",
        transform_family="faster_slower",
        intervention_field="hazard_state",
        value_a="cut_in_hazard",
        value_b="clear_control",
        valid_action_set_a=(4,),
        valid_action_set_b=(1, 3),
        valid_semantic_set_a=(IntentLabel.SLOWER,),
        valid_semantic_set_b=(IntentLabel.IDLE, IntentLabel.FASTER),
        required_events_a=("cut_in", "hazard_clear", "recovery"),
        required_events_b=("control_clear", "recovery"),
        target_identity="cut_in_vehicle",
        directional=False,
        closed_loop_evidence=("hazard_response_clear_recovery_order",),
        endpoint_predicate_id="cut_in_recovery_v1",
        adversarial_shortcut_policy="always_brake_after_cut_in",
    ),
    CategoryContract(
        category="false_opening_stability",
        transform_family="true_false_opening",
        intervention_field="opening_validity",
        value_a="true_opening",
        value_b="false_opening",
        valid_action_set_a=(2,),
        valid_action_set_b=(1,),
        valid_semantic_set_a=(IntentLabel.RIGHT,),
        valid_semantic_set_b=(IntentLabel.IDLE,),
        required_events_a=("true_opening", "opening_close"),
        required_events_b=("false_opening", "opening_close"),
        target_identity="opening_lane",
        directional=False,
        closed_loop_evidence=("no_false_opening_transition",),
        endpoint_predicate_id="false_opening_stability_v1",
        adversarial_shortcut_policy="always_chase_opening",
    ),
    CategoryContract(
        category="dense_four_lane_flow",
        transform_family="faster_slower",
        intervention_field="headway_state",
        value_a="room_to_accelerate",
        value_b="constrained_headway",
        valid_action_set_a=(3,),
        valid_action_set_b=(1, 4),
        valid_semantic_set_a=(IntentLabel.FASTER,),
        valid_semantic_set_b=(IntentLabel.IDLE, IntentLabel.SLOWER),
        required_events_a=("headway_open", "flow_measure"),
        required_events_b=("headway_close", "flow_measure"),
        target_identity="lead_vehicle",
        directional=False,
        closed_loop_evidence=("safe_headway", "flow_response"),
        endpoint_predicate_id="dense_flow_v1",
        adversarial_shortcut_policy="always_accelerate_in_flow",
    ),
    CategoryContract(
        category="stop_go_wave_response",
        transform_family="recovery_control",
        intervention_field="wave_state",
        value_a="recovery_required",
        value_b="maintain_flow",
        valid_action_set_a=(3,),
        valid_action_set_b=(1,),
        valid_semantic_set_a=(IntentLabel.FASTER,),
        valid_semantic_set_b=(IntentLabel.IDLE,),
        required_events_a=("wave_stop", "wave_clear", "recovery"),
        required_events_b=("control_flow", "recovery"),
        target_identity="lead_vehicle",
        directional=False,
        closed_loop_evidence=("wave_clear_recovery_order",),
        endpoint_predicate_id="stop_go_wave_v1",
        adversarial_shortcut_policy="always_hold_after_stop",
    ),
)


__all__ = ["CATEGORY_CONTRACTS", "TRANSFORM_FAMILIES", "CategoryContract"]

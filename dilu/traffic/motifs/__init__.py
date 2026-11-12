"""Interaction motifs for Traffic V3 (spec section 6): registry, factory and motif classes."""

from __future__ import annotations

from .base import PLACEMENT_BUBBLE_M, Motif, MotifStatus, ScriptedActor, actor_profile, front_ttc, place_actor
from .registry import MOTIFS, build_motif, register_motif
from .longitudinal import HardBrakeLeader, SlowTruck, StopAndGoWave  # noqa: E402  (registers)
from .lateral import ClosingGap, CutIn, RearFastApproacher, side_lane  # noqa: E402  (registers)
from .geometry import EgoOnRampMerge, RampMerge, TakeExit, WorkZone  # noqa: E402  (registers)

__all__ = [
    "MOTIFS",
    "PLACEMENT_BUBBLE_M",
    "ClosingGap",
    "CutIn",
    "EgoOnRampMerge",
    "HardBrakeLeader",
    "Motif",
    "MotifStatus",
    "RampMerge",
    "RearFastApproacher",
    "ScriptedActor",
    "SlowTruck",
    "StopAndGoWave",
    "TakeExit",
    "WorkZone",
    "actor_profile",
    "build_motif",
    "front_ttc",
    "place_actor",
    "register_motif",
    "side_lane",
]

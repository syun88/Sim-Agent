"""Declarative Brain -> Body contracts for general physical manipulation."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

import numpy as np


class ContactMode(str, Enum):
    """Universal physical contact regimes executed by the Body/Cerebellum."""

    FREE_TRANSIT = "free_transit"
    PINCH_ENGAGE = "pinch_engage"
    PINCH_TRANSPORT = "pinch_transport"
    POUR_CONTROL = "pour_control"
    CONTACT_RELEASE = "contact_release"


@dataclass(frozen=True)
class PoseFreedom:
    """Which degrees of freedom at the target/contact pose are unconstrained by the task."""

    free_z_rot: bool = False
    symmetric_faces: int = 1  # 4 for cube side faces, 0 for continuous cylindrical symmetry
    upright_only: bool = True
    allowed_tilt_deg: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class SafetyConstraints:
    """Physical safety & scene preservation invariants enforced by the Body."""

    min_obstacle_clearance_m: float = 0.020
    target_body_clearance_m: float = 0.003
    joint_limit_margin_rad: float = 0.02
    preserve_stationary: bool = True
    max_disturbance_m: float = 0.005
    careful: bool = False


@dataclass(frozen=True)
class PlaceConstraint:
    """Constraint for placing a held object inside a semantic target or relative to another object."""

    target: str
    relation: Literal["in", "on", "left_of", "right_of", "front_of", "behind", "near"] = "in"
    distance_cm: float | None = None
    keep_holding: bool = False
    freedom: PoseFreedom = field(default_factory=lambda: PoseFreedom(free_z_rot=True, symmetric_faces=4))


@dataclass(frozen=True)
class TransferConstraint:
    """Constraint for transferring physical hold of an object between two limbs."""

    receiver: str
    destination_hint: np.ndarray | None = None
    freedom: PoseFreedom = field(default_factory=lambda: PoseFreedom(free_z_rot=True, symmetric_faces=4))


@dataclass(frozen=True)
class PourConstraint:
    """Closed-loop fluid transfer constraint without hardcoded angle tables."""

    target_vessel: str
    target_volume_ml: float = 20.0
    max_spill_ml: float = 0.1
    min_vessel_clearance_m: float = 0.0025
    upright_return: bool = True
    return_position: tuple[float, float, float] | None = None
    pour_style: Literal["slow", "normal", "fast"] = "normal"
    pour_all: bool = False


@dataclass(frozen=True)
class BodyGoal:
    """A high-level Brain goal handed to the Body executor."""

    kind: Literal["place", "hold", "release", "pour", "move_relative", "approach", "safe_retreat", "handover"]
    obj: str | None = None
    target: str | None = None
    arm: str | None = None
    receiver: str | None = None
    relation: Literal["in", "on", "left_of", "right_of", "front_of", "behind", "near"] = "in"
    distance_cm: float | None = None
    volume_ml: float = 20.0
    max_spill_ml: float = 0.1
    direction: str | None = None
    freedom: PoseFreedom = field(default_factory=PoseFreedom)
    safety: SafetyConstraints = field(default_factory=SafetyConstraints)
    action_index: int | None = None
    upright_return: bool = True
    speed: Literal["slow", "normal", "fast"] = "normal"
    careful: bool = False
    keep_holding: bool = False
    pour_style: Literal["slow", "normal", "fast"] = "normal"
    pour_all: bool = False

"""Brain + Body/Cerebellum manipulation architecture package."""
from __future__ import annotations

import os

from backend.app.body.brain import Brain
from backend.app.body.contracts import (
    BodyGoal,
    ContactMode,
    PlaceConstraint,
    PoseFreedom,
    PourConstraint,
    SafetyConstraints,
    TransferConstraint,
)
from backend.app.body.fluid import FluidPourModel, FluidPourState, VesselProfile
from backend.app.body.primitives import BodyExecutor
from backend.app.body.solver import (
    HeldObjectSpec,
    IKSolution,
    MinimalHandoverPlan,
    path_is_clear_generic,
    plan_minimal_handover,
    plan_minimal_safe_retreat,
    plan_minimal_transit,
    solve_minimal_ik,
)


def body_prototype_enabled() -> bool:
    return os.getenv("OPENARM_BODY_PROTOTYPE", "0").strip().lower() in {"1", "true", "yes", "on"}


__all__ = [
    "BodyExecutor",
    "BodyGoal",
    "Brain",
    "ContactMode",
    "FluidPourModel",
    "FluidPourState",
    "HeldObjectSpec",
    "IKSolution",
    "MinimalHandoverPlan",
    "PlaceConstraint",
    "PoseFreedom",
    "PourConstraint",
    "SafetyConstraints",
    "TransferConstraint",
    "VesselProfile",
    "body_prototype_enabled",
    "path_is_clear_generic",
    "plan_minimal_handover",
    "plan_minimal_safe_retreat",
    "plan_minimal_transit",
    "solve_minimal_ik",
]

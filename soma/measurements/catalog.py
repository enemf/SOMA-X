# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical made-to-measure catalog used by the SOMA tailoring extension.

The catalog deliberately excludes head, hand, and foot accessory measurements.  It
contains the 66 body and configuration values that are useful when generating a
tailoring body.  Not every value belongs in the same parameter space:

``shape``
    A tape, length, width, or angle measured from the neutral body geometry.
``pose``
    A natural-stance configuration that must be represented by joint pose rather
    than permanently baked into the surface.
``profile``
    A dimensionless semantic body-shape control that is re-measured from geometry.

Keeping this distinction in the public contract prevents a fitter from silently
distorting anatomy in order to satisfy posture inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MeasurementUnit = Literal["cm", "deg", "score"]
MeasurementDomain = Literal["shape", "pose", "profile"]
MeasurementTier = Literal["P0", "P1", "CFG"]


@dataclass(frozen=True)
class MeasurementDefinition:
    """Stable metadata for one measurement/control in the 66-value contract."""

    name: str
    group: str
    tier: MeasurementTier
    unit: MeasurementUnit
    domain: MeasurementDomain
    tolerance: float


def _definition(
    name: str,
    group: str,
    tier: MeasurementTier,
    unit: MeasurementUnit = "cm",
    domain: MeasurementDomain = "shape",
) -> MeasurementDefinition:
    if unit == "cm":
        tolerance = 0.5 if tier == "P0" else 0.75
    elif unit == "deg":
        tolerance = 1.0
    else:
        tolerance = 0.05
    return MeasurementDefinition(name, group, tier, unit, domain, tolerance)


MEASUREMENT_CATALOG: tuple[MeasurementDefinition, ...] = (
    _definition("stature_cm", "global", "P0"),
    _definition("neck_circumference_cm", "torso", "P0"),
    _definition("shoulder_to_shoulder_cm", "torso", "P0"),
    _definition("across_front_cm", "torso", "P0"),
    _definition("across_back_cm", "torso", "P0"),
    _definition("armscye_depth_cm", "torso", "P0"),
    _definition("armscye_circumference_cm", "torso", "P0"),
    _definition("high_bust_circumference_cm", "torso", "P0"),
    _definition("chest_bust_circumference_cm", "torso", "P0"),
    _definition("underbust_circumference_cm", "torso", "P0"),
    _definition("waist_circumference_cm", "torso", "P0"),
    _definition("abdomen_circumference_cm", "torso", "P0"),
    _definition("high_hip_circumference_cm", "torso", "P0"),
    _definition("seat_circumference_cm", "torso", "P0"),
    _definition("hps_to_waist_front_cm", "vertical", "P0"),
    _definition("hps_to_waist_back_cm", "vertical", "P0"),
    _definition("waist_to_armpit_cm", "vertical", "P0"),
    _definition("waist_to_hips_cm", "vertical", "P0"),
    _definition("shoulder_to_elbow_cm", "arm", "P0"),
    _definition("shoulder_to_wrist_cm", "arm", "P0"),
    _definition("biceps_circumference_cm", "arm", "P0"),
    _definition("wrist_circumference_cm", "arm", "P0"),
    _definition("cross_seam_cm", "lower_body", "P0"),
    _definition("crotch_depth_cm", "lower_body", "P0"),
    _definition("waist_to_floor_cm", "lower_body", "P0"),
    _definition("inseam_cm", "lower_body", "P0"),
    _definition("waist_to_knee_cm", "lower_body", "P0"),
    _definition("upper_leg_circumference_cm", "lower_body", "P0"),
    _definition("knee_circumference_cm", "lower_body", "P0"),
    _definition("calf_circumference_cm", "lower_body", "P0"),
    _definition("ankle_circumference_cm", "lower_body", "P0"),
    _definition("shoulder_slope_deg", "posture", "P0", "deg", "pose"),
    _definition("bust_front_cm", "pattern_arc", "P1"),
    _definition("high_bust_front_cm", "pattern_arc", "P1"),
    _definition("front_waist_arc_cm", "pattern_arc", "P1"),
    _definition("back_waist_arc_cm", "pattern_arc", "P1"),
    _definition("front_seat_arc_cm", "pattern_arc", "P1"),
    _definition("back_seat_arc_cm", "pattern_arc", "P1"),
    _definition("front_shoulder_to_shoulder_cm", "pattern_width", "P1"),
    _definition("back_shoulder_to_shoulder_cm", "pattern_width", "P1"),
    _definition("bust_span_cm", "bust", "P1"),
    _definition("hps_to_bust_cm", "bust", "P1"),
    _definition("bust_point_to_underbust_cm", "bust", "P1"),
    _definition("waist_to_underbust_cm", "bust", "P1"),
    _definition("across_bust_cm", "bust", "P1"),
    _definition("center_front_to_waist_cm", "vertical", "P1"),
    _definition("center_back_to_waist_cm", "vertical", "P1"),
    _definition("shoulder_length_cm", "vertical", "P1"),
    _definition("cross_seam_front_cm", "lower_body", "P1"),
    _definition("waist_to_seat_cm", "lower_body", "P1"),
    _definition("waist_to_upper_leg_cm", "lower_body", "P1"),
    _definition("elbow_circumference_cm", "arm", "P1"),
    _definition("forearm_circumference_cm", "arm", "P1"),
    _definition("shoulder_slope_left_deg", "configuration", "CFG", "deg", "pose"),
    _definition("shoulder_slope_right_deg", "configuration", "CFG", "deg", "pose"),
    _definition("shoulder_height_asymmetry_cm", "configuration", "CFG", "cm", "pose"),
    _definition("forward_head_angle_deg", "configuration", "CFG", "deg", "pose"),
    _definition("torso_lean_angle_deg", "configuration", "CFG", "deg", "pose"),
    _definition("shoulder_protraction_score", "configuration", "CFG", "score", "pose"),
    _definition("upper_back_curvature_score", "configuration", "CFG", "score", "pose"),
    _definition("pelvic_tilt_deg", "configuration", "CFG", "deg", "pose"),
    _definition("abdomen_profile_score", "configuration", "CFG", "score", "profile"),
    _definition("seat_profile_score", "configuration", "CFG", "score", "profile"),
    _definition("arm_pitch_deg", "configuration", "CFG", "deg", "pose"),
    _definition("arm_length_delta_cm", "configuration", "CFG"),
    _definition("leg_length_alignment_score", "configuration", "CFG", "score", "pose"),
)

MEASUREMENT_BY_NAME = {definition.name: definition for definition in MEASUREMENT_CATALOG}
MEASUREMENT_NAMES = tuple(definition.name for definition in MEASUREMENT_CATALOG)
SHAPE_MEASUREMENT_NAMES = tuple(
    definition.name for definition in MEASUREMENT_CATALOG if definition.domain == "shape"
)
POSE_MEASUREMENT_NAMES = tuple(
    definition.name for definition in MEASUREMENT_CATALOG if definition.domain == "pose"
)
PROFILE_MEASUREMENT_NAMES = tuple(
    definition.name for definition in MEASUREMENT_CATALOG if definition.domain == "profile"
)
NEUTRAL_CONTROL_NAMES = SHAPE_MEASUREMENT_NAMES + PROFILE_MEASUREMENT_NAMES

if len(MEASUREMENT_CATALOG) != 66:  # pragma: no cover - import-time contract guard
    raise RuntimeError(f"Expected 66 measurements, got {len(MEASUREMENT_CATALOG)}")
if len(MEASUREMENT_BY_NAME) != len(MEASUREMENT_CATALOG):  # pragma: no cover
    raise RuntimeError("Measurement catalog contains duplicate names")


def measurements_for_domain(domain: MeasurementDomain) -> tuple[MeasurementDefinition, ...]:
    """Return catalog entries controlled by a particular parameter domain."""

    return tuple(definition for definition in MEASUREMENT_CATALOG if definition.domain == domain)


__all__ = [
    "MEASUREMENT_BY_NAME",
    "MEASUREMENT_CATALOG",
    "MEASUREMENT_NAMES",
    "NEUTRAL_CONTROL_NAMES",
    "POSE_MEASUREMENT_NAMES",
    "PROFILE_MEASUREMENT_NAMES",
    "SHAPE_MEASUREMENT_NAMES",
    "MeasurementDefinition",
    "MeasurementDomain",
    "MeasurementTier",
    "MeasurementUnit",
    "measurements_for_domain",
]

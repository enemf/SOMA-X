# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measurement-driven tailoring extensions for SOMA-X."""

from .catalog import (
    MEASUREMENT_BY_NAME,
    MEASUREMENT_CATALOG,
    MEASUREMENT_NAMES,
    NEUTRAL_CONTROL_NAMES,
    POSE_MEASUREMENT_NAMES,
    PROFILE_MEASUREMENT_NAMES,
    SHAPE_MEASUREMENT_NAMES,
    MeasurementDefinition,
    measurements_for_domain,
)
from .controller import (
    KNOWN_CONTROL_DEPENDENCIES,
    HybridControlDiagnostics,
    HybridControlOutput,
    HybridMeasurementController,
    build_hybrid_measurement_controller,
)
from .fitter import MeasurementFitResult, SOMAMeasurementFitter
from .measurer import SOMATailorMeasurer
from .morph import (
    MorphBasisDiagnostics,
    SemanticMorphBasis,
    build_measurement_gradient_basis,
)

__all__ = [
    "MEASUREMENT_BY_NAME",
    "MEASUREMENT_CATALOG",
    "MEASUREMENT_NAMES",
    "NEUTRAL_CONTROL_NAMES",
    "POSE_MEASUREMENT_NAMES",
    "PROFILE_MEASUREMENT_NAMES",
    "SHAPE_MEASUREMENT_NAMES",
    "KNOWN_CONTROL_DEPENDENCIES",
    "HybridControlDiagnostics",
    "HybridControlOutput",
    "HybridMeasurementController",
    "MeasurementDefinition",
    "MeasurementFitResult",
    "MorphBasisDiagnostics",
    "SOMATailorMeasurer",
    "SOMAMeasurementFitter",
    "SemanticMorphBasis",
    "build_measurement_gradient_basis",
    "build_hybrid_measurement_controller",
    "measurements_for_domain",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
from pathlib import Path

import pytest
import torch

from soma.measurements import (
    MEASUREMENT_BY_NAME,
    MEASUREMENT_CATALOG,
    MEASUREMENT_NAMES,
    NEUTRAL_CONTROL_NAMES,
    POSE_MEASUREMENT_NAMES,
    PROFILE_MEASUREMENT_NAMES,
    SHAPE_MEASUREMENT_NAMES,
    HybridMeasurementController,
    SemanticMorphBasis,
    SOMAMeasurementFitter,
    SOMATailorMeasurer,
    build_measurement_gradient_basis,
)
from soma.measurements.geometry import soft_tape_circumference


@pytest.fixture
def data_root():
    return Path(__file__).resolve().parents[1] / "assets"


def test_tailor_catalog_is_stable_66_value_contract():
    assert len(MEASUREMENT_CATALOG) == 66
    assert len(MEASUREMENT_NAMES) == 66
    assert len(set(MEASUREMENT_NAMES)) == 66
    assert tuple(MEASUREMENT_BY_NAME) == MEASUREMENT_NAMES
    assert {entry.domain for entry in MEASUREMENT_CATALOG} == {"shape", "pose", "profile"}
    assert MEASUREMENT_NAMES[0] == "stature_cm"
    assert MEASUREMENT_NAMES[-1] == "leg_length_alignment_score"
    assert len(SHAPE_MEASUREMENT_NAMES) == 53
    assert len(POSE_MEASUREMENT_NAMES) == 11
    assert len(PROFILE_MEASUREMENT_NAMES) == 2
    assert len(NEUTRAL_CONTROL_NAMES) == 55
    assert set(NEUTRAL_CONTROL_NAMES).isdisjoint(POSE_MEASUREMENT_NAMES)


def test_hybrid_controller_exposes_every_non_pose_value_and_propagates_dependencies():
    num_native = 20 + 68 + 6 + 1
    inverse = torch.zeros(num_native, len(NEUTRAL_CONTROL_NAMES))
    inverse[: len(NEUTRAL_CONTROL_NAMES)] = torch.eye(len(NEUTRAL_CONTROL_NAMES))
    controller = HybridMeasurementController(
        control_names=NEUTRAL_CONTROL_NAMES,
        surface_direction_names=(),
        active_identity_indices=tuple(range(20)),
        reference_values=torch.ones(len(NEUTRAL_CONTROL_NAMES)),
        tolerances=torch.ones(len(NEUTRAL_CONTROL_NAMES)),
        native_standard_deviations=torch.ones(num_native),
        surface_standard_deviations=torch.empty(0),
        inverse_response=inverse,
        surface_directions=torch.empty(0, 4, 3),
        normalized_projection=torch.eye(len(NEUTRAL_CONTROL_NAMES)),
        singular_values=torch.ones(len(NEUTRAL_CONTROL_NAMES)),
        effective_rank=46,
        num_identity_coeffs=45,
        num_scale_params=68,
    )

    for name in NEUTRAL_CONTROL_NAMES:
        deltas = controller.tensor_from_mapping({name: 1.0})
        assert deltas.shape == (1, 55)
        assert deltas.abs().sum() > 0
        output = controller(deltas)
        assert output.standardized_channels.abs().sum() > 0

    waist = controller.tensor_from_mapping({"waist_to_seat_cm": 2.0})
    for alias in (
        "waist_to_hips_cm",
        "crotch_depth_cm",
        "waist_to_seat_cm",
        "waist_to_upper_leg_cm",
    ):
        assert waist[0, NEUTRAL_CONTROL_NAMES.index(alias)] == 2.0
    with pytest.raises(KeyError):
        controller.tensor_from_mapping({"pelvic_tilt_deg": 1.0})


def test_soft_tape_measures_cylinder_and_backpropagates():
    radius = 0.1
    angles = torch.arange(128, dtype=torch.float32) * (2 * torch.pi / 128)
    rings = []
    for y in (-0.01, 0.0, 0.01):
        rings.append(
            torch.stack(
                (
                    radius * torch.cos(angles),
                    torch.full_like(angles, y),
                    radius * torch.sin(angles),
                ),
                dim=-1,
            )
        )
    vertices = torch.cat(rings, dim=0).unsqueeze(0).requires_grad_(True)
    mask = torch.ones(vertices.shape[1], dtype=torch.bool)
    center = torch.zeros(1, 3)
    axis = torch.tensor([[0.0, 1.0, 0.0]])

    result = soft_tape_circumference(
        vertices,
        mask,
        center,
        axis,
        band_width=0.006,
        support_temperature=0.001,
        num_samples=96,
    )
    assert result.perimeter.item() == pytest.approx(2 * math.pi * radius, abs=0.012)
    assert (result.front_arc + result.back_arc).item() == pytest.approx(
        result.perimeter.item(), abs=1e-6
    )
    result.perimeter.sum().backward()
    assert vertices.grad is not None
    assert torch.isfinite(vertices.grad).all()
    assert vertices.grad.abs().sum() > 0


def test_semantic_morph_basis_applies_named_deltas():
    deltas = torch.zeros(2, 4, 3)
    deltas[0, :, 0] = 0.5
    deltas[1, :, 1] = 2.0
    basis = SemanticMorphBasis(deltas, ("width", "height"))
    coefficients = basis.coefficients_from_mapping({"height": 3.0})
    offsets = basis(coefficients)
    assert offsets.shape == (1, 4, 3)
    torch.testing.assert_close(offsets[0, :, 0], torch.zeros(4))
    torch.testing.assert_close(offsets[0, :, 1], torch.full((4,), 6.0))


def test_gradient_basis_decouples_linear_measurements():
    class LinearMeasurer:
        def __call__(self, vertices, _joints, *, names):
            weights = torch.linspace(-1.0, 1.0, vertices.shape[1], device=vertices.device)
            values = {
                "x": (vertices[..., 0] * weights).sum(dim=1),
                "y": (vertices[..., 1] * weights).sum(dim=1),
            }
            return {name: values[name] for name in names}

    vertices = torch.randn(1, 12, 3) * 0.1
    joints = torch.zeros(1, 1, 3)
    basis, diagnostics = build_measurement_gradient_basis(
        LinearMeasurer(), vertices, joints, ["x", "y"], smoothing_steps=0
    )
    assert basis.deltas.shape == (2, 12, 3)
    torch.testing.assert_close(
        diagnostics.response_matrix,
        torch.eye(2),
        atol=3e-4,
        rtol=3e-4,
    )


@pytest.mark.cpu
@pytest.mark.asset_heavy
def test_soma_rest_shape_offset_hook_runs_before_skeleton_fit(data_root):
    from soma import SOMALayer

    layer = SOMALayer(
        data_root=data_root,
        lod="low",
        device="cpu",
        identity_model_type="soma",
        mode="dense",
        correctives_model_path=None,
    )
    identity = torch.zeros(1, layer.identity_model.num_identity_coeffs)
    layer.prepare_identity(identity, repose_to_bind_pose=False)
    reference = layer._cached_identity_rest_shape.detach().clone()
    offsets = torch.zeros_like(reference)
    offsets[:, 100:120, 2] = 0.01

    layer.prepare_identity(
        identity,
        repose_to_bind_pose=False,
        rest_shape_offsets=offsets,
    )
    torch.testing.assert_close(layer._cached_identity_rest_shape, reference + offsets)


@pytest.mark.cpu
@pytest.mark.asset_heavy
def test_mhr_tailor_measurer_returns_66_finite_differentiable_values(data_root):
    from soma import SOMALayer

    layer = SOMALayer(
        data_root=data_root,
        lod="low",
        device="cpu",
        identity_model_type="mhr",
        mode="dense",
        correctives_model_path=None,
    )
    measurer = SOMATailorMeasurer.from_layer(layer, num_tape_samples=24)
    identity = torch.zeros(1, 45, requires_grad=True)
    scales = torch.zeros(1, 68, requires_grad=True)
    layer.prepare_identity(identity, scales, repose_to_bind_pose=False)
    values = measurer.measure_prepared_layer(layer)

    assert tuple(values) == MEASUREMENT_NAMES
    assert all(value.shape == (1,) for value in values.values())
    assert all(torch.isfinite(value).all() for value in values.values())
    loss = values["waist_circumference_cm"] + values["shoulder_to_wrist_cm"]
    loss.backward()
    assert identity.grad is not None and identity.grad.abs().sum() > 0
    assert scales.grad is not None and scales.grad.abs().sum() > 0


@pytest.mark.cpu
@pytest.mark.asset_heavy
def test_mhr_measurement_fitter_reduces_target_residual(data_root):
    from soma import SOMALayer

    layer = SOMALayer(
        data_root=data_root,
        lod="low",
        device="cpu",
        identity_model_type="mhr",
        mode="dense",
        correctives_model_path=None,
    )
    measurer = SOMATailorMeasurer.from_layer(layer, num_tape_samples=24)
    identity = torch.zeros(1, 45)
    scales = torch.zeros(1, 68)
    layer.prepare_identity(identity, scales, repose_to_bind_pose=False)
    baseline = measurer.measure_prepared_layer(
        layer, names=("stature_cm", "waist_circumference_cm")
    )
    targets = {
        "stature_cm": baseline["stature_cm"].item() + 2.0,
        "waist_circumference_cm": baseline["waist_circumference_cm"].item() - 2.0,
    }
    initial_error = sum(abs(baseline[name].item() - target) for name, target in targets.items())

    result = SOMAMeasurementFitter(layer, measurer).fit(
        targets,
        steps=3,
        learning_rate=0.01,
    )
    final_error = sum(abs(result.residuals[name].item()) for name in targets)
    assert final_error < initial_error
    assert result.loss_history[-1] < result.loss_history[0]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hybrid neutral-body controls spanning MHR, skeleton scale, and surface morphs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .catalog import MEASUREMENT_BY_NAME, NEUTRAL_CONTROL_NAMES

SURFACE_CONTROL_TOKENS = (
    "circumference",
    "_arc_",
    "across_",
    "bust_front",
    "bust_point",
    "bust_span",
    "center_back",
    "center_front",
    "cross_seam",
    "hps_to_bust",
    "hps_to_waist",
    "profile_score",
    "shoulder_to_shoulder",
)


KNOWN_CONTROL_DEPENDENCIES = (
    ("armscye_depth_cm", "waist_to_armpit_cm"),
    ("shoulder_to_shoulder_cm", "back_shoulder_to_shoulder_cm"),
    ("across_front_cm", "high_bust_front_cm"),
    (
        "waist_to_hips_cm",
        "crotch_depth_cm",
        "waist_to_seat_cm",
        "waist_to_upper_leg_cm",
    ),
    (
        "high_bust_circumference_cm",
        "across_front_cm",
        "across_back_cm",
    ),
    (
        "waist_circumference_cm",
        "front_waist_arc_cm",
        "back_waist_arc_cm",
    ),
    (
        "seat_circumference_cm",
        "front_seat_arc_cm",
        "back_seat_arc_cm",
    ),
)


@dataclass(frozen=True)
class HybridControlOutput:
    """MHR and surface deltas produced from named neutral-body controls."""

    identity_delta: torch.Tensor
    scale_delta: torch.Tensor
    bone_length_flexibles_delta: torch.Tensor
    global_scale: torch.Tensor
    rest_shape_offsets: torch.Tensor
    standardized_channels: torch.Tensor


@dataclass(frozen=True)
class HybridControlDiagnostics:
    """Local controllability evidence around the calibration body."""

    control_names: tuple[str, ...]
    surface_direction_names: tuple[str, ...]
    effective_rank: int
    num_channels: int
    singular_values: torch.Tensor
    normalized_projection: torch.Tensor
    known_dependencies: tuple[tuple[str, ...], ...]


def is_surface_control(name: str) -> bool:
    """Whether a neutral measurement should receive a local surface channel."""

    if name not in NEUTRAL_CONTROL_NAMES:
        return False
    return any(token in name for token in SURFACE_CONTROL_TOKENS)


def _smooth_directions(directions: torch.Tensor, faces: torch.Tensor, steps: int) -> torch.Tensor:
    if steps <= 0 or directions.numel() == 0:
        return directions
    faces = faces.to(device=directions.device, dtype=torch.long)
    edges = torch.cat(
        (
            faces[:, (0, 1)],
            faces[:, (1, 0)],
            faces[:, (1, 2)],
            faces[:, (2, 1)],
            faces[:, (2, 0)],
            faces[:, (0, 2)],
        ),
        dim=0,
    )
    source, target = edges[:, 0], edges[:, 1]
    degree = torch.zeros(directions.shape[1], device=directions.device, dtype=directions.dtype)
    degree.index_add_(0, target, torch.ones_like(target, dtype=directions.dtype))
    result = directions
    for _ in range(steps):
        neighbour_sum = torch.zeros_like(result)
        neighbour_sum.index_add_(1, target, result[:, source])
        neighbour_mean = neighbour_sum / degree.clamp_min(1.0)[None, :, None]
        result = 0.55 * result + 0.45 * neighbour_mean
    return result


def _grad_or_zeros(
    value: torch.Tensor,
    parameters: tuple[torch.Tensor, ...],
    *,
    retain_graph: bool,
) -> tuple[torch.Tensor, ...]:
    if not value.requires_grad:
        return tuple(torch.zeros_like(parameter) for parameter in parameters)
    gradients = torch.autograd.grad(
        value.sum(),
        parameters,
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True,
    )
    return tuple(
        torch.zeros_like(parameter) if gradient is None else gradient
        for parameter, gradient in zip(parameters, gradients, strict=True)
    )


def _arm_asymmetry_direction(
    vertices: torch.Tensor,
    joints: torch.Tensor,
    measurer,
) -> torch.Tensor:
    """Create a smooth right-minus-left arm-length rest-shape direction."""

    direction = torch.zeros_like(vertices)
    for side, sign in (("Left", -1.0), ("Right", 1.0)):
        shoulder = measurer._joint(joints, f"{side}Arm")[0]
        wrist = measurer._joint(joints, f"{side}Hand")[0]
        axis_vector = wrist - shoulder
        length = torch.linalg.vector_norm(axis_vector).clamp_min(1e-6)
        axis = axis_vector / length
        mask = measurer._mask(f"{side.lower()}_arm")
        selected = vertices[0, mask]
        progress = ((selected - shoulder) @ axis / length).clamp(0.0, 1.15)
        direction[0, mask] = sign * progress[:, None] * axis[None, :] * 0.005
    return direction


def _empirical_surface_response(
    layer,
    measurer,
    control_names: tuple[str, ...],
    direction_names: tuple[str, ...],
    directions: torch.Tensor,
    reference_values: torch.Tensor,
) -> torch.Tensor:
    """Re-fit the skeleton after each surface perturbation and measure its response."""

    identity = torch.zeros(1, layer.identity_model.num_identity_coeffs, device=layer.device)
    scales = torch.zeros(1, layer.num_scale_params, device=layer.device)
    bone_flexibles = torch.zeros(1, 6, device=layer.device)
    columns = []
    with torch.no_grad():
        for name, direction in zip(direction_names, directions, strict=True):
            epsilon = 0.05 if MEASUREMENT_BY_NAME[name].unit == "score" else 0.5
            layer.prepare_identity(
                identity,
                scales,
                repose_to_bind_pose=False,
                kwargs={"bone_length_flexibles": bone_flexibles},
                rest_shape_offsets=direction.unsqueeze(0) * epsilon,
            )
            achieved = measurer.measure_prepared_layer(layer, names=control_names)
            values = torch.stack([achieved[control][0] for control in control_names])
            columns.append((values - reference_values) / epsilon)
        layer.prepare_identity(
            identity,
            scales,
            repose_to_bind_pose=False,
            kwargs={"bone_length_flexibles": bone_flexibles},
        )
    return torch.stack(columns, dim=1)


class HybridMeasurementController(nn.Module):
    """Map all 55 non-pose catalog values to feasible local body changes.

    Controls are expressed as deltas in their catalog units.  The inverse map is
    calibrated around the neutral MHR body and combines four parameter families:
    MHR body identity, MHR joint/body scaling, six bone-length flexibles, and
    differentiable surface directions.  Redundant tailoring values are projected
    to the nearest locally consistent combination rather than allowed to tear the
    mesh or contradict one another.
    """

    def __init__(
        self,
        *,
        control_names: tuple[str, ...],
        surface_direction_names: tuple[str, ...],
        active_identity_indices: tuple[int, ...],
        reference_values: torch.Tensor,
        tolerances: torch.Tensor,
        native_standard_deviations: torch.Tensor,
        surface_standard_deviations: torch.Tensor,
        inverse_response: torch.Tensor,
        surface_directions: torch.Tensor,
        normalized_projection: torch.Tensor,
        singular_values: torch.Tensor,
        effective_rank: int,
        num_identity_coeffs: int,
        num_scale_params: int,
    ) -> None:
        super().__init__()
        if tuple(control_names) != tuple(NEUTRAL_CONTROL_NAMES):
            raise ValueError("control_names must contain the stable 55 non-pose catalog values")
        self.control_names = tuple(control_names)
        self.surface_direction_names = tuple(surface_direction_names)
        self.active_identity_indices = tuple(active_identity_indices)
        self.effective_rank = int(effective_rank)
        self.num_identity_coeffs = int(num_identity_coeffs)
        self.num_scale_params = int(num_scale_params)
        self.register_buffer("reference_values", reference_values)
        self.register_buffer("tolerances", tolerances)
        self.register_buffer("native_standard_deviations", native_standard_deviations)
        self.register_buffer("surface_standard_deviations", surface_standard_deviations)
        self.register_buffer("inverse_response", inverse_response)
        self.register_buffer("surface_directions", surface_directions)
        self.register_buffer("normalized_projection", normalized_projection)
        self.register_buffer("singular_values", singular_values)

    @property
    def num_controls(self) -> int:
        return len(self.control_names)

    @property
    def num_native_channels(self) -> int:
        return len(self.active_identity_indices) + self.num_scale_params + 6 + 1

    @property
    def num_channels(self) -> int:
        return self.num_native_channels + len(self.surface_direction_names)

    @property
    def diagnostics(self) -> HybridControlDiagnostics:
        return HybridControlDiagnostics(
            control_names=self.control_names,
            surface_direction_names=self.surface_direction_names,
            effective_rank=self.effective_rank,
            num_channels=self.num_channels,
            singular_values=self.singular_values.detach().clone(),
            normalized_projection=self.normalized_projection.detach().clone(),
            known_dependencies=KNOWN_CONTROL_DEPENDENCIES,
        )

    def tensor_from_mapping(
        self,
        values: Mapping[str, float | torch.Tensor],
        *,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """Create a dense control-delta tensor from a partial name/value mapping."""

        unknown = sorted(set(values) - set(self.control_names))
        if unknown:
            raise KeyError(f"Unknown or pose-domain controls: {unknown}")
        result = torch.zeros(
            batch_size,
            self.num_controls,
            device=self.reference_values.device,
            dtype=self.reference_values.dtype,
        )
        for name, value in values.items():
            item = torch.as_tensor(value, device=result.device, dtype=result.dtype)
            if item.ndim == 0:
                result[:, self.control_names.index(name)] = item
            elif item.shape == (batch_size,):
                result[:, self.control_names.index(name)] = item
            else:
                raise ValueError(f"Control {name!r} must be scalar or have shape ({batch_size},)")
        provided = set(values)

        def propagate_aliases(names: tuple[str, ...]) -> None:
            supplied = [name for name in names if name in provided]
            if not supplied:
                return
            source = result[:, self.control_names.index(supplied[0])]
            for name in supplied[1:]:
                candidate = result[:, self.control_names.index(name)]
                if not torch.allclose(source, candidate, atol=1e-5, rtol=1e-5):
                    raise ValueError(f"Inconsistent dependent controls: {supplied}")
            for name in names:
                result[:, self.control_names.index(name)] = source

        propagate_aliases(("armscye_depth_cm", "waist_to_armpit_cm"))
        propagate_aliases(("shoulder_to_shoulder_cm", "back_shoulder_to_shoulder_cm"))
        propagate_aliases(("across_front_cm", "high_bust_front_cm"))
        propagate_aliases(
            (
                "waist_to_hips_cm",
                "crotch_depth_cm",
                "waist_to_seat_cm",
                "waist_to_upper_leg_cm",
            )
        )

        def propagate_sum(total: str, front: str, back: str) -> None:
            total_index = self.control_names.index(total)
            front_index = self.control_names.index(front)
            back_index = self.control_names.index(back)
            has_total = total in provided
            has_front = front in provided
            has_back = back in provided
            if has_total and not has_front and not has_back:
                reference_front = self.reference_values[front_index]
                reference_back = self.reference_values[back_index]
                ratio = reference_front / (reference_front + reference_back).clamp_min(1e-6)
                result[:, front_index] = result[:, total_index] * ratio
                result[:, back_index] = result[:, total_index] * (1.0 - ratio)
            elif has_front or has_back:
                result[:, total_index] = result[:, front_index] + result[:, back_index]

        propagate_sum(
            "high_bust_circumference_cm",
            "across_front_cm",
            "across_back_cm",
        )
        result[:, self.control_names.index("high_bust_front_cm")] = result[
            :, self.control_names.index("across_front_cm")
        ]
        propagate_sum(
            "waist_circumference_cm",
            "front_waist_arc_cm",
            "back_waist_arc_cm",
        )
        propagate_sum(
            "seat_circumference_cm",
            "front_seat_arc_cm",
            "back_seat_arc_cm",
        )
        return result

    def deltas_from_targets(
        self,
        targets: Mapping[str, float | torch.Tensor],
        *,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """Convert absolute measurement targets to deltas from the calibration body."""

        deltas = {
            name: torch.as_tensor(value, device=self.reference_values.device)
            - self.reference_values[self.control_names.index(name)]
            for name, value in targets.items()
        }
        return self.tensor_from_mapping(deltas, batch_size=batch_size)

    def enforce_consistency(self, control_deltas: torch.Tensor) -> torch.Tensor:
        """Project dense deltas onto exact algebraic relationships in the catalog."""

        result = control_deltas.clone()

        def average_aliases(names: tuple[str, ...]) -> None:
            indices = [self.control_names.index(name) for name in names]
            shared = result[:, indices].mean(dim=1)
            result[:, indices] = shared[:, None]

        average_aliases(("armscye_depth_cm", "waist_to_armpit_cm"))
        average_aliases(("shoulder_to_shoulder_cm", "back_shoulder_to_shoulder_cm"))
        average_aliases(("across_front_cm", "high_bust_front_cm"))
        average_aliases(
            (
                "waist_to_hips_cm",
                "crotch_depth_cm",
                "waist_to_seat_cm",
                "waist_to_upper_leg_cm",
            )
        )
        for total, front, back in (
            ("high_bust_circumference_cm", "across_front_cm", "across_back_cm"),
            ("waist_circumference_cm", "front_waist_arc_cm", "back_waist_arc_cm"),
            ("seat_circumference_cm", "front_seat_arc_cm", "back_seat_arc_cm"),
        ):
            result[:, self.control_names.index(total)] = (
                result[:, self.control_names.index(front)]
                + result[:, self.control_names.index(back)]
            )
        result[:, self.control_names.index("high_bust_front_cm")] = result[
            :, self.control_names.index("across_front_cm")
        ]
        return result

    def forward(
        self,
        control_deltas: torch.Tensor,
        *,
        channel_clip: float = 4.0,
        enforce_consistency: bool = True,
    ) -> HybridControlOutput:
        if control_deltas.ndim != 2 or control_deltas.shape[1] != self.num_controls:
            raise ValueError(
                f"control_deltas must have shape (B, {self.num_controls}), "
                f"got {tuple(control_deltas.shape)}"
            )
        if channel_clip <= 0:
            raise ValueError("channel_clip must be positive")
        control_deltas = control_deltas.to(
            device=self.reference_values.device,
            dtype=self.reference_values.dtype,
        )
        if enforce_consistency:
            control_deltas = self.enforce_consistency(control_deltas)
        normalized_deltas = control_deltas / self.tolerances[None, :]
        channels = normalized_deltas @ self.inverse_response.T
        channels = channels.clamp(-channel_clip, channel_clip)

        native = channels[:, : self.num_native_channels] * self.native_standard_deviations
        cursor = 0
        identity_active = native[:, cursor : cursor + len(self.active_identity_indices)]
        cursor += len(self.active_identity_indices)
        scale_delta = native[:, cursor : cursor + self.num_scale_params]
        cursor += self.num_scale_params
        bone_delta = native[:, cursor : cursor + 6]
        cursor += 6
        log_global_scale = native[:, cursor]

        identity_delta = torch.zeros(
            control_deltas.shape[0],
            self.num_identity_coeffs,
            device=control_deltas.device,
            dtype=control_deltas.dtype,
        )
        identity_delta[:, self.active_identity_indices] = identity_active
        surface_channels = channels[:, self.num_native_channels :]
        if self.surface_direction_names:
            surface_coefficients = surface_channels * self.surface_standard_deviations
            offsets = torch.einsum("bs,svc->bvc", surface_coefficients, self.surface_directions)
        else:
            offsets = torch.zeros(
                control_deltas.shape[0],
                self.surface_directions.shape[1],
                3,
                device=control_deltas.device,
                dtype=control_deltas.dtype,
            )
        return HybridControlOutput(
            identity_delta=identity_delta,
            scale_delta=scale_delta,
            bone_length_flexibles_delta=bone_delta,
            global_scale=torch.exp(log_global_scale),
            rest_shape_offsets=offsets,
            standardized_channels=channels,
        )

    def save(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> None:
        payload = {
            "control_names": np.asarray(self.control_names),
            "surface_direction_names": np.asarray(self.surface_direction_names),
            "active_identity_indices": np.asarray(self.active_identity_indices, dtype=np.int64),
            "reference_values": self.reference_values.detach().cpu().numpy(),
            "tolerances": self.tolerances.detach().cpu().numpy(),
            "native_standard_deviations": self.native_standard_deviations.detach().cpu().numpy(),
            "surface_standard_deviations": self.surface_standard_deviations.detach().cpu().numpy(),
            "inverse_response": self.inverse_response.detach().cpu().numpy(),
            "surface_directions": self.surface_directions.detach().cpu().numpy(),
            "normalized_projection": self.normalized_projection.detach().cpu().numpy(),
            "singular_values": self.singular_values.detach().cpu().numpy(),
            "effective_rank": np.asarray(self.effective_rank, dtype=np.int64),
            "num_identity_coeffs": np.asarray(self.num_identity_coeffs, dtype=np.int64),
            "num_scale_params": np.asarray(self.num_scale_params, dtype=np.int64),
            "metadata_json": np.asarray(json.dumps(dict(metadata or {}), sort_keys=True)),
        }
        np.savez_compressed(path, **payload)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: torch.device | str | None = None,
    ) -> HybridMeasurementController:
        """Load a controller saved by :meth:`save` without executable pickles."""

        with np.load(path, allow_pickle=False) as data:

            def tensor(name: str) -> torch.Tensor:
                return torch.as_tensor(data[name], device=device, dtype=torch.float32)

            return cls(
                control_names=tuple(str(name) for name in data["control_names"].tolist()),
                surface_direction_names=tuple(
                    str(name) for name in data["surface_direction_names"].tolist()
                ),
                active_identity_indices=tuple(
                    int(index) for index in data["active_identity_indices"].tolist()
                ),
                reference_values=tensor("reference_values"),
                tolerances=tensor("tolerances"),
                native_standard_deviations=tensor("native_standard_deviations"),
                surface_standard_deviations=tensor("surface_standard_deviations"),
                inverse_response=tensor("inverse_response"),
                surface_directions=tensor("surface_directions"),
                normalized_projection=tensor("normalized_projection"),
                singular_values=tensor("singular_values"),
                effective_rank=int(data["effective_rank"]),
                num_identity_coeffs=int(data["num_identity_coeffs"]),
                num_scale_params=int(data["num_scale_params"]),
            )


def build_hybrid_measurement_controller(
    layer,
    measurer,
    *,
    control_names: tuple[str, ...] = NEUTRAL_CONTROL_NAMES,
    active_identity_indices: tuple[int, ...] = tuple(range(20)),
    smoothing_steps: int = 2,
    ridge: float = 1e-5,
) -> tuple[HybridMeasurementController, HybridControlDiagnostics]:
    """Calibrate a regularized local inverse for every non-pose measurement."""

    if layer.identity_model_type != "mhr":
        raise ValueError("The hybrid controller currently requires the MHR identity backend")
    if tuple(control_names) != tuple(NEUTRAL_CONTROL_NAMES):
        raise ValueError("The full 55-value neutral control contract is required")
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    device = layer.device
    dtype = torch.float32
    identity = torch.zeros(
        1, layer.identity_model.num_identity_coeffs, device=device, requires_grad=True
    )
    scales = torch.zeros(1, layer.num_scale_params, device=device, requires_grad=True)
    bone_flexibles = torch.zeros(1, 6, device=device, requires_grad=True)
    log_global_scale = torch.zeros(1, device=device, requires_grad=True)
    layer.prepare_identity(
        identity,
        scales,
        repose_to_bind_pose=False,
        global_scale=torch.exp(log_global_scale),
        kwargs={"bone_length_flexibles": bone_flexibles},
    )
    values = measurer.measure_prepared_layer(layer, names=control_names)
    reference_values = torch.stack([values[name][0] for name in control_names]).detach()
    reference_vertices = layer._cached_rest_shape.detach().clone()
    public_bind = layer.public_bind_transforms_world(layer._cached_bind_transforms_world)
    reference_joints = public_bind[..., :3, 3].detach().clone()

    native_parameters = (identity, scales, bone_flexibles, log_global_scale)
    native_rows = []
    for index, name in enumerate(control_names):
        gradients = _grad_or_zeros(
            values[name], native_parameters, retain_graph=index + 1 < len(control_names)
        )
        native_rows.append(
            torch.cat(
                (
                    gradients[0][0, list(active_identity_indices)],
                    gradients[1].reshape(-1),
                    gradients[2].reshape(-1),
                    gradients[3].reshape(-1),
                )
            )
        )
    native_jacobian = torch.stack(native_rows)

    surface_vertices = reference_vertices.clone().requires_grad_(True)
    surface_values = measurer(surface_vertices, reference_joints, names=control_names)
    surface_gradient_rows = []
    for index, name in enumerate(control_names):
        gradient = _grad_or_zeros(
            surface_values[name],
            (surface_vertices,),
            retain_graph=index + 1 < len(control_names),
        )[0][0]
        surface_gradient_rows.append(gradient.reshape(-1))
    surface_jacobian = torch.stack(surface_gradient_rows)

    surface_indices = [
        index
        for index, name in enumerate(control_names)
        if is_surface_control(name)
        and float(surface_jacobian[index].square().sum().detach().cpu()) > 1e-12
    ]
    if surface_indices:
        selected_gradients = surface_jacobian[surface_indices].reshape(
            len(surface_indices), reference_vertices.shape[1], 3
        )
        gradient_norms = selected_gradients.square().sum(dim=(1, 2)).clamp_min(1e-12)
        surface_directions = selected_gradients / gradient_norms[:, None, None]
        surface_directions = surface_directions - surface_directions.mean(dim=1, keepdim=True)
        surface_directions = _smooth_directions(surface_directions, layer.faces, smoothing_steps)
        diagonal_response = torch.einsum(
            "sv,sv->s",
            surface_jacobian[surface_indices],
            surface_directions.reshape(len(surface_indices), -1),
        )
        safe_response = torch.where(
            diagonal_response.abs() < 1e-8,
            torch.ones_like(diagonal_response),
            diagonal_response,
        )
        surface_directions = surface_directions / safe_response[:, None, None]
    else:
        surface_directions = torch.empty(
            0, reference_vertices.shape[1], 3, device=device, dtype=dtype
        )

    surface_direction_names = tuple(control_names[index] for index in surface_indices)
    arm_asymmetry = _arm_asymmetry_direction(reference_vertices, reference_joints, measurer)[0]
    surface_directions = torch.cat((surface_directions, arm_asymmetry.unsqueeze(0)), dim=0)
    surface_direction_names = (*surface_direction_names, "arm_length_delta_cm")
    surface_response = _empirical_surface_response(
        layer,
        measurer,
        tuple(control_names),
        surface_direction_names,
        surface_directions,
        reference_values,
    )
    own_indices = torch.as_tensor(
        [control_names.index(name) for name in surface_direction_names],
        device=device,
        dtype=torch.long,
    )
    own_response = surface_response[own_indices, torch.arange(len(own_indices), device=device)]
    if bool((own_response.abs() < 1e-5).any()):
        failed = [
            name
            for name, response in zip(surface_direction_names, own_response.tolist(), strict=True)
            if abs(response) < 1e-5
        ]
        raise RuntimeError(f"Surface directions have no empirical response: {failed}")
    surface_directions = surface_directions / own_response[:, None, None]
    surface_response = surface_response / own_response[None, :]

    tolerances = torch.as_tensor(
        [MEASUREMENT_BY_NAME[name].tolerance for name in control_names],
        device=device,
        dtype=dtype,
    )
    native_standard_deviations = torch.cat(
        (
            torch.ones(len(active_identity_indices), device=device, dtype=dtype),
            torch.full((layer.num_scale_params,), 0.10, device=device, dtype=dtype),
            torch.full((6,), 0.18, device=device, dtype=dtype),
            torch.full((1,), 0.08, device=device, dtype=dtype),
        )
    )
    surface_standard_deviations = torch.as_tensor(
        [
            0.10 if MEASUREMENT_BY_NAME[name].unit == "score" else 2.0
            for name in surface_direction_names
        ],
        device=device,
        dtype=dtype,
    )
    native_response = native_jacobian * native_standard_deviations[None, :]
    if surface_direction_names:
        surface_response = surface_response * surface_standard_deviations[None, :]
    combined_response = torch.cat((native_response, surface_response), dim=1)
    normalized_response = combined_response / tolerances[:, None]
    gram = normalized_response @ normalized_response.T
    identity_matrix = torch.eye(len(control_names), device=device, dtype=dtype)
    regularizer = ridge * torch.diagonal(gram).mean().clamp_min(1e-6)
    inverse_response = normalized_response.T @ torch.linalg.solve(
        gram + regularizer * identity_matrix, identity_matrix
    )
    projection = normalized_response @ inverse_response
    singular_values = torch.linalg.svdvals(normalized_response)
    cutoff = singular_values.max() * 1e-4
    effective_rank = int((singular_values > cutoff).sum().detach().cpu())
    controller = HybridMeasurementController(
        control_names=tuple(control_names),
        surface_direction_names=surface_direction_names,
        active_identity_indices=tuple(active_identity_indices),
        reference_values=reference_values,
        tolerances=tolerances,
        native_standard_deviations=native_standard_deviations,
        surface_standard_deviations=surface_standard_deviations,
        inverse_response=inverse_response.detach(),
        surface_directions=surface_directions.detach(),
        normalized_projection=projection.detach(),
        singular_values=singular_values.detach(),
        effective_rank=effective_rank,
        num_identity_coeffs=layer.identity_model.num_identity_coeffs,
        num_scale_params=layer.num_scale_params,
    )
    return controller, controller.diagnostics


__all__ = [
    "KNOWN_CONTROL_DEPENDENCIES",
    "HybridControlDiagnostics",
    "HybridControlOutput",
    "HybridMeasurementController",
    "build_hybrid_measurement_controller",
    "is_surface_control",
]

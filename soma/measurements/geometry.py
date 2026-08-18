# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differentiable tape and landmark geometry for SOMA body measurements.

The routines in this module intentionally avoid mesh-plane intersection.  A hard
intersection changes topology whenever an edge crosses the cutting plane, making it
awkward for gradient-based fitting.  Instead, a narrow Gaussian band selects the
cross-section and a soft support function traces the outside of the body.  The result
behaves like a convex tailor's tape and remains differentiable with respect to every
selected vertex.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SoftTapeResult:
    """A differentiable closed tape contour and its front/back decomposition."""

    perimeter: torch.Tensor
    front_arc: torch.Tensor
    back_arc: torch.Tensor
    support_points: torch.Tensor


def _validate_vertices(vertices: torch.Tensor) -> None:
    if vertices.ndim != 3 or vertices.shape[-1] != 3:
        raise ValueError(f"vertices must have shape (B, V, 3), got {tuple(vertices.shape)}")


def _validate_mask(mask: torch.Tensor, num_vertices: int) -> torch.Tensor:
    if mask.ndim != 1 or mask.shape[0] != num_vertices:
        raise ValueError(f"mask must have shape ({num_vertices},), got {tuple(mask.shape)}")
    mask = mask.to(dtype=torch.bool)
    if int(mask.sum()) < 8:
        raise ValueError("measurement mask must select at least 8 vertices")
    return mask


def _orthonormal_plane_basis(axis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    axis = F.normalize(axis, dim=-1)
    y_ref = torch.zeros_like(axis)
    y_ref[..., 1] = 1.0
    x_ref = torch.zeros_like(axis)
    x_ref[..., 0] = 1.0
    use_y = axis[..., 1].abs() < 0.9
    ref = torch.where(use_y.unsqueeze(-1), y_ref, x_ref)
    basis_u = F.normalize(torch.linalg.cross(axis, ref, dim=-1), dim=-1)
    basis_v = F.normalize(torch.linalg.cross(axis, basis_u, dim=-1), dim=-1)
    return axis, basis_u, basis_v


def _band_penalty(distance: torch.Tensor, width: float) -> torch.Tensor:
    """Smooth narrow-band penalty with stronger far-field rejection than a Gaussian."""

    normalized = distance / width
    return 0.5 * normalized.square() + 0.125 * normalized.pow(4)


def soft_extreme(
    values: torch.Tensor,
    *,
    temperature: float,
    largest: bool,
    dim: int = -1,
) -> torch.Tensor:
    """Smooth approximation of ``max`` or ``min`` in the units of ``values``."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    signed = values if largest else -values
    result = temperature * torch.logsumexp(signed / temperature, dim=dim)
    return result if largest else -result


def soft_range(values: torch.Tensor, *, temperature: float, dim: int = -1) -> torch.Tensor:
    """Differentiable max-minus-min extent."""

    return soft_extreme(values, temperature=temperature, largest=True, dim=dim) - soft_extreme(
        values, temperature=temperature, largest=False, dim=dim
    )


def soft_tape_circumference(
    vertices: torch.Tensor,
    mask: torch.Tensor,
    center: torch.Tensor,
    axis: torch.Tensor,
    *,
    band_width: float = 0.015,
    support_temperature: float = 0.004,
    front_temperature: float = 0.01,
    num_samples: int = 96,
    radial_limit: float | torch.Tensor | None = None,
) -> SoftTapeResult:
    """Trace a soft convex tape around an arbitrary anatomical axis.

    Args:
        vertices: Body vertices with shape ``(B, V, 3)``.
        mask: Fixed topology mask selecting the relevant body region.
        center: Cross-section centre, shape ``(B, 3)``.
        axis: Cross-section normal / local limb axis, shape ``(B, 3)``.
        band_width: Gaussian axial selection width in vertex units.
        support_temperature: Softmax temperature in vertex units.
        front_temperature: Soft front/back split around world ``+Z``.
        num_samples: Number of angular support directions.
        radial_limit: Optional local radius cap used to reject shoulder/hip
            attachment vertices when measuring a limb. Scalar or ``(B,)`` tensor.
    """

    _validate_vertices(vertices)
    mask = _validate_mask(mask.to(vertices.device), vertices.shape[1])
    if center.shape != (vertices.shape[0], 3) or axis.shape != center.shape:
        raise ValueError("center and axis must both have shape (B, 3)")
    if band_width <= 0 or support_temperature <= 0 or front_temperature <= 0:
        raise ValueError("tape widths and temperatures must be positive")
    if num_samples < 12:
        raise ValueError("num_samples must be at least 12")

    selected = vertices[:, mask]
    rel = selected - center[:, None, :]
    axis, basis_u, basis_v = _orthonormal_plane_basis(axis)
    axial_distance = torch.einsum("bvc,bc->bv", rel, axis)
    plane_coords = torch.stack(
        (
            torch.einsum("bvc,bc->bv", rel, basis_u),
            torch.einsum("bvc,bc->bv", rel, basis_v),
        ),
        dim=-1,
    )

    angles = torch.arange(num_samples, device=vertices.device, dtype=vertices.dtype)
    angles = angles * (2.0 * torch.pi / num_samples)
    directions = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
    projection = torch.einsum("bvc,sc->bsv", plane_coords, directions)
    axial_penalty = _band_penalty(axial_distance, band_width)
    scores = projection / support_temperature - axial_penalty[:, None, :]
    if radial_limit is not None:
        limit = torch.as_tensor(radial_limit, dtype=vertices.dtype, device=vertices.device)
        if limit.ndim == 0:
            limit = limit.expand(vertices.shape[0])
        if limit.shape != (vertices.shape[0],):
            raise ValueError("radial_limit must be a scalar or have shape (B,)")
        radial_distance = torch.linalg.vector_norm(plane_coords, dim=-1)
        radial_excess = torch.relu(radial_distance - limit[:, None])
        scores = scores - _band_penalty(radial_excess, max(band_width, 1e-6))[:, None, :]
    weights = torch.softmax(scores, dim=-1)
    support_2d = torch.einsum("bsv,bvc->bsc", weights, plane_coords)

    support_points = (
        center[:, None, :]
        + support_2d[..., 0:1] * basis_u[:, None, :]
        + support_2d[..., 1:2] * basis_v[:, None, :]
    )
    next_points = torch.roll(support_points, shifts=-1, dims=1)
    segment_lengths = torch.linalg.vector_norm(next_points - support_points, dim=-1)
    perimeter = segment_lengths.sum(dim=-1)

    midpoint_z = 0.5 * (support_points[..., 2] + next_points[..., 2])
    front_weight = torch.sigmoid((midpoint_z - center[:, None, 2]) / front_temperature)
    front_arc = (segment_lengths * front_weight).sum(dim=-1)
    back_arc = perimeter - front_arc
    return SoftTapeResult(perimeter, front_arc, back_arc, support_points)


def soft_band_point(
    vertices: torch.Tensor,
    mask: torch.Tensor,
    center: torch.Tensor,
    axis: torch.Tensor,
    direction: torch.Tensor,
    *,
    band_width: float = 0.015,
    temperature: float = 0.004,
) -> torch.Tensor:
    """Return a differentiable surface support point in a narrow cross-section."""

    _validate_vertices(vertices)
    mask = _validate_mask(mask.to(vertices.device), vertices.shape[1])
    selected = vertices[:, mask]
    rel = selected - center[:, None, :]
    axis = F.normalize(axis, dim=-1)
    direction = F.normalize(direction, dim=-1)
    axial_distance = torch.einsum("bvc,bc->bv", rel, axis)
    projection = torch.einsum("bvc,bc->bv", rel, direction)
    scores = projection / temperature - _band_penalty(axial_distance, band_width)
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("bv,bvc->bc", weights, selected)


def soft_band_extent(
    vertices: torch.Tensor,
    mask: torch.Tensor,
    center: torch.Tensor,
    axis: torch.Tensor,
    direction: torch.Tensor,
    *,
    band_width: float = 0.015,
    temperature: float = 0.004,
) -> torch.Tensor:
    """Measure a soft width/depth through a narrow anatomical cross-section."""

    positive = soft_band_point(
        vertices,
        mask,
        center,
        axis,
        direction,
        band_width=band_width,
        temperature=temperature,
    )
    negative = soft_band_point(
        vertices,
        mask,
        center,
        axis,
        -direction,
        band_width=band_width,
        temperature=temperature,
    )
    unit_direction = F.normalize(direction, dim=-1)
    return torch.einsum("bc,bc->b", positive - negative, unit_direction).abs()


def soft_vertical_surface_path(
    vertices: torch.Tensor,
    mask: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    *,
    front: bool,
    num_samples: int = 24,
    band_width: float = 0.018,
    support_temperature: float = 0.004,
    lateral_width: float = 0.05,
) -> torch.Tensor:
    """Approximate a front/back vertical tape path between two landmarks."""

    _validate_vertices(vertices)
    mask = _validate_mask(mask.to(vertices.device), vertices.shape[1])
    if start.shape != (vertices.shape[0], 3) or end.shape != start.shape:
        raise ValueError("start and end must have shape (B, 3)")
    if num_samples < 3:
        raise ValueError("num_samples must be at least 3")

    selected = vertices[:, mask]
    t = torch.linspace(0.0, 1.0, num_samples, device=vertices.device, dtype=vertices.dtype)
    guide = start[:, None, :] * (1.0 - t[None, :, None]) + end[:, None, :] * t[None, :, None]
    y_distance = selected[:, None, :, 1] - guide[:, :, None, 1]
    x_distance = selected[:, None, :, 0] - guide[:, :, None, 0]
    z_sign = 1.0 if front else -1.0
    scores = (
        z_sign * selected[:, None, :, 2] / support_temperature
        - _band_penalty(y_distance, band_width)
        - _band_penalty(x_distance, lateral_width)
    )
    weights = torch.softmax(scores, dim=-1)
    points = torch.einsum("bsv,bvc->bsc", weights, selected)
    return torch.linalg.vector_norm(points[:, 1:] - points[:, :-1], dim=-1).sum(dim=-1)


def angle_to_horizontal_degrees(vector: torch.Tensor) -> torch.Tensor:
    """Unsigned elevation angle of a vector relative to the world XZ plane."""

    horizontal = torch.linalg.vector_norm(vector[..., (0, 2)], dim=-1)
    return torch.rad2deg(torch.atan2(vector[..., 1].abs(), horizontal.clamp_min(1e-8)))


def signed_sagittal_angle_degrees(vector: torch.Tensor) -> torch.Tensor:
    """Signed forward/back angle relative to world ``+Y`` in the YZ plane."""

    return torch.rad2deg(torch.atan2(vector[..., 2], vector[..., 1].clamp_min(1e-8)))


def point_to_line_distance(
    point: torch.Tensor, line_start: torch.Tensor, line_end: torch.Tensor
) -> torch.Tensor:
    """Euclidean distance from batched points to batched infinite lines."""

    direction = F.normalize(line_end - line_start, dim=-1)
    rel = point - line_start
    rejection = rel - torch.einsum("bc,bc->b", rel, direction)[:, None] * direction
    return torch.linalg.vector_norm(rejection, dim=-1)


__all__ = [
    "SoftTapeResult",
    "angle_to_horizontal_degrees",
    "point_to_line_distance",
    "signed_sagittal_angle_degrees",
    "soft_band_extent",
    "soft_band_point",
    "soft_extreme",
    "soft_range",
    "soft_tape_circumference",
    "soft_vertical_surface_path",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Semantic rest-shape morphs generated from differentiable measurements."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class MorphBasisDiagnostics:
    """Linearized measurement response of a generated semantic morph basis."""

    measurement_names: tuple[str, ...]
    response_matrix: torch.Tensor
    condition_number: float


class SemanticMorphBasis(nn.Module):
    """Named vertex-delta basis applied to a SOMA identity rest shape.

    Each coefficient uses the unit of its source measurement.  For example, a
    ``waist_circumference_cm`` coefficient of ``+2`` requests approximately two
    centimetres of local waist change around the reference body.  The final fitter
    always re-measures the mesh, so this first-order convention is never trusted as
    an exact result.
    """

    def __init__(
        self,
        deltas: torch.Tensor,
        names: tuple[str, ...] | list[str],
        *,
        trainable: bool = False,
    ) -> None:
        super().__init__()
        if deltas.ndim != 3 or deltas.shape[-1] != 3:
            raise ValueError("deltas must have shape (K, V, 3)")
        if len(names) != deltas.shape[0]:
            raise ValueError("names must contain one entry per morph delta")
        if len(set(names)) != len(names):
            raise ValueError("morph names must be unique")
        self.names = tuple(str(name) for name in names)
        if trainable:
            self.deltas = nn.Parameter(deltas)
        else:
            self.register_buffer("deltas", deltas, persistent=True)

    @property
    def num_morphs(self) -> int:
        return len(self.names)

    @property
    def num_vertices(self) -> int:
        return int(self.deltas.shape[1])

    def forward(self, coefficients: torch.Tensor) -> torch.Tensor:
        if coefficients.ndim != 2 or coefficients.shape[1] != self.num_morphs:
            raise ValueError(
                f"coefficients must have shape (B, {self.num_morphs}), "
                f"got {tuple(coefficients.shape)}"
            )
        return torch.einsum("bk,kvc->bvc", coefficients, self.deltas)

    def coefficients_from_mapping(
        self,
        values: dict[str, float | torch.Tensor],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Create a single-batch coefficient tensor from a name/value mapping."""

        result = torch.zeros(
            1,
            self.num_morphs,
            device=device if device is not None else self.deltas.device,
            dtype=dtype if dtype is not None else self.deltas.dtype,
        )
        for name, value in values.items():
            if name not in self.names:
                raise KeyError(f"Unknown semantic morph {name!r}")
            result[0, self.names.index(name)] = torch.as_tensor(value, device=result.device)
        return result

    def save(self, path: str | Path, *, metadata: dict[str, Any] | None = None) -> None:
        """Save basis data without pickling executable Python objects."""

        payload = {
            "deltas": self.deltas.detach().cpu().numpy(),
            "names": np.asarray(self.names),
            "metadata_json": np.asarray(json.dumps(metadata or {}, sort_keys=True)),
        }
        np.savez_compressed(path, **payload)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> SemanticMorphBasis:
        """Load a basis saved by :meth:`save`."""

        with np.load(path, allow_pickle=False) as data:
            deltas = torch.as_tensor(data["deltas"], dtype=dtype, device=device)
            names = tuple(str(name) for name in data["names"].tolist())
        return cls(deltas, names)


def _smooth_deltas(deltas: torch.Tensor, faces: torch.Tensor, steps: int) -> torch.Tensor:
    if steps <= 0:
        return deltas
    faces = faces.to(device=deltas.device, dtype=torch.long)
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
    degree = torch.zeros(deltas.shape[1], device=deltas.device, dtype=deltas.dtype)
    degree.index_add_(0, target, torch.ones_like(target, dtype=deltas.dtype))
    result = deltas
    for _ in range(steps):
        neighbour_sum = torch.zeros_like(result)
        neighbour_sum.index_add_(1, target, result[:, source])
        neighbour_mean = neighbour_sum / degree.clamp_min(1.0)[None, :, None]
        result = 0.5 * result + 0.5 * neighbour_mean
    return result


def build_measurement_gradient_basis(
    measurer,
    reference_vertices: torch.Tensor,
    reference_joints: torch.Tensor,
    measurement_names: list[str] | tuple[str, ...],
    *,
    faces: torch.Tensor | None = None,
    ridge: float = 1e-4,
    smoothing_steps: int = 2,
) -> tuple[SemanticMorphBasis, MorphBasisDiagnostics]:
    """Generate locally decoupled semantic morphs from measurement gradients.

    This is a deterministic geometry operation, not neural-network training.  The
    gradients form a measurement Jacobian.  Its damped right pseudoinverse produces
    the smallest local vertex displacement for a unit change of each measurement.
    Optional mesh-neighbour smoothing is followed by a second response correction so
    the named controls remain locally decoupled.
    """

    if reference_vertices.shape[0] != 1 or reference_joints.shape[0] != 1:
        raise ValueError("basis generation currently expects one reference body")
    if not measurement_names:
        raise ValueError("measurement_names must not be empty")
    if ridge <= 0:
        raise ValueError("ridge must be positive")

    vertices = reference_vertices.detach().clone().requires_grad_(True)
    joints = reference_joints.detach()
    values = measurer(vertices, joints, names=measurement_names)
    gradient_rows = []
    for index, name in enumerate(measurement_names):
        gradient = torch.autograd.grad(
            values[name].sum(),
            vertices,
            retain_graph=index + 1 < len(measurement_names),
            create_graph=False,
        )[0]
        gradient_rows.append(gradient[0].reshape(-1))
    jacobian = torch.stack(gradient_rows, dim=0)

    gram = jacobian @ jacobian.T
    scale = torch.diagonal(gram).mean().clamp_min(torch.finfo(gram.dtype).eps)
    identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    inverse = torch.linalg.solve(gram + ridge * scale * identity, identity)
    basis_rows = (jacobian.T @ inverse).T.reshape(len(measurement_names), *vertices.shape[1:])
    basis_rows = basis_rows - basis_rows.mean(dim=1, keepdim=True)
    if faces is not None:
        basis_rows = _smooth_deltas(basis_rows, faces, smoothing_steps)

    response = jacobian @ basis_rows.reshape(len(measurement_names), -1).T
    correction = torch.linalg.solve(response + ridge * identity, identity)
    basis_rows = (basis_rows.reshape(len(measurement_names), -1).T @ correction).T.reshape_as(
        basis_rows
    )
    response = jacobian @ basis_rows.reshape(len(measurement_names), -1).T
    condition_number = float(torch.linalg.cond(response).detach().cpu())
    basis = SemanticMorphBasis(basis_rows.detach(), tuple(measurement_names))
    diagnostics = MorphBasisDiagnostics(tuple(measurement_names), response.detach(), condition_number)
    return basis, diagnostics


__all__ = [
    "MorphBasisDiagnostics",
    "SemanticMorphBasis",
    "build_measurement_gradient_basis",
]

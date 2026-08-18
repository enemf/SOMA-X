# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inverse fitting from centimetre targets to an MHR-backed SOMA body."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .catalog import MEASUREMENT_BY_NAME
from .morph import SemanticMorphBasis


@dataclass(frozen=True)
class MeasurementFitResult:
    """Parameters and honest post-fit residuals returned by the fitter."""

    identity_coeffs: torch.Tensor
    scale_params: torch.Tensor | None
    global_scale: torch.Tensor
    morph_coeffs: torch.Tensor | None
    achieved: dict[str, torch.Tensor]
    residuals: dict[str, torch.Tensor]
    loss_history: tuple[float, ...]


class SOMAMeasurementFitter:
    """Optimize SOMA/MHR identity and semantic morphs against tape measurements.

    The fitter intentionally handles neutral-shape and profile measurements only.
    Catalog values in the ``pose`` domain are rejected instead of being baked into
    anatomy.  A separate natural-stance pose fitter can consume those values later.
    """

    def __init__(
        self,
        layer,
        measurer,
        morph_basis: SemanticMorphBasis | None = None,
        *,
        identity_active_indices: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        self.layer = layer
        self.measurer = measurer
        self.morph_basis = morph_basis
        num_identity = layer.identity_model.num_identity_coeffs
        if identity_active_indices is None:
            identity_active_indices = tuple(range(20 if layer.identity_model_type == "mhr" else num_identity))
        if not identity_active_indices:
            raise ValueError("identity_active_indices must not be empty")
        if min(identity_active_indices) < 0 or max(identity_active_indices) >= num_identity:
            raise ValueError("identity_active_indices contains an out-of-range coefficient")
        self.identity_active_indices = tuple(int(index) for index in identity_active_indices)

    def _initial_identity(self, value: torch.Tensor | None) -> torch.Tensor:
        count = self.layer.identity_model.num_identity_coeffs
        if value is None:
            return torch.zeros(1, count, device=self.layer.device)
        if value.shape != (1, count):
            raise ValueError(f"initial_identity must have shape (1, {count})")
        return value.detach().clone().to(self.layer.device)

    def _initial_scales(self, value: torch.Tensor | None) -> torch.Tensor | None:
        count = self.layer.num_scale_params
        if count is None:
            if value is not None:
                raise ValueError("this identity backend does not accept scale parameters")
            return None
        if value is None:
            fill = 1.0 if self.layer.identity_model_type == "soma" else 0.0
            return torch.full((1, count), fill, device=self.layer.device)
        if value.shape != (1, count):
            raise ValueError(f"initial_scale_params must have shape (1, {count})")
        return value.detach().clone().to(self.layer.device)

    def fit(
        self,
        targets: dict[str, float | torch.Tensor],
        *,
        initial_identity: torch.Tensor | None = None,
        initial_scale_params: torch.Tensor | None = None,
        initial_morph_coeffs: torch.Tensor | None = None,
        steps: int = 200,
        learning_rate: float = 0.03,
        fit_scale_params: bool = True,
        fit_global_scale: bool = True,
        identity_regularization: float = 2e-3,
        scale_regularization: float = 2e-3,
        morph_regularization: float = 1e-3,
        callback: Any | None = None,
    ) -> MeasurementFitResult:
        """Fit one body and return achieved values rather than echoing targets."""

        if not targets:
            raise ValueError("targets must not be empty")
        if steps <= 0 or learning_rate <= 0:
            raise ValueError("steps and learning_rate must be positive")
        unknown = sorted(set(targets) - set(MEASUREMENT_BY_NAME))
        if unknown:
            raise KeyError(f"Unknown measurements: {unknown}")
        pose_targets = sorted(
            name for name in targets if MEASUREMENT_BY_NAME[name].domain == "pose"
        )
        if pose_targets:
            raise ValueError(
                "Neutral-shape fitting cannot consume pose-domain targets: "
                + ", ".join(pose_targets)
            )

        base_identity = self._initial_identity(initial_identity)
        identity_delta = torch.nn.Parameter(
            torch.zeros(1, len(self.identity_active_indices), device=self.layer.device)
        )
        identity_projection = torch.zeros(
            len(self.identity_active_indices),
            base_identity.shape[1],
            device=self.layer.device,
            dtype=base_identity.dtype,
        )
        identity_projection[
            torch.arange(len(self.identity_active_indices), device=self.layer.device),
            torch.as_tensor(self.identity_active_indices, device=self.layer.device),
        ] = 1.0

        base_scales = self._initial_scales(initial_scale_params)
        scale_delta = None
        if base_scales is not None and fit_scale_params:
            scale_delta = torch.nn.Parameter(torch.zeros_like(base_scales))
        log_global_scale = torch.nn.Parameter(torch.zeros(1, device=self.layer.device))

        morph_coeffs = None
        if self.morph_basis is not None:
            self.morph_basis = self.morph_basis.to(self.layer.device)
            if initial_morph_coeffs is None:
                initial_morph_coeffs = torch.zeros(
                    1,
                    self.morph_basis.num_morphs,
                    device=self.layer.device,
                )
            if initial_morph_coeffs.shape != (1, self.morph_basis.num_morphs):
                raise ValueError(
                    "initial_morph_coeffs must have shape "
                    f"(1, {self.morph_basis.num_morphs})"
                )
            morph_coeffs = torch.nn.Parameter(
                initial_morph_coeffs.detach().clone().to(self.layer.device)
            )

        parameters = [identity_delta]
        if scale_delta is not None:
            parameters.append(scale_delta)
        if fit_global_scale:
            parameters.append(log_global_scale)
        if morph_coeffs is not None:
            parameters.append(morph_coeffs)
        optimizer = torch.optim.Adam(parameters, lr=learning_rate)

        target_tensors = {
            name: torch.as_tensor(value, device=self.layer.device, dtype=base_identity.dtype).reshape(1)
            for name, value in targets.items()
        }
        loss_history: list[float] = []
        active_names = tuple(targets)

        def current_parameters():
            identity = base_identity + identity_delta @ identity_projection
            scales = base_scales if scale_delta is None else base_scales + scale_delta
            global_scale = torch.exp(log_global_scale) if fit_global_scale else torch.ones_like(log_global_scale)
            offsets = self.morph_basis(morph_coeffs) if morph_coeffs is not None else None
            return identity, scales, global_scale, offsets

        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            identity, scales, global_scale, offsets = current_parameters()
            self.layer.prepare_identity(
                identity,
                scales,
                repose_to_bind_pose=False,
                global_scale=global_scale,
                rest_shape_offsets=offsets,
            )
            achieved = self.measurer.measure_prepared_layer(self.layer, names=active_names)
            residual_terms = []
            for name, target in target_tensors.items():
                tolerance = MEASUREMENT_BY_NAME[name].tolerance
                normalized = (achieved[name] - target) / tolerance
                residual_terms.append(F.smooth_l1_loss(normalized, torch.zeros_like(normalized)))
            measurement_loss = torch.stack(residual_terms).mean()
            regularization = identity_regularization * identity_delta.square().mean()
            if scale_delta is not None:
                regularization = regularization + scale_regularization * scale_delta.square().mean()
            if morph_coeffs is not None:
                regularization = regularization + morph_regularization * morph_coeffs.square().mean()
            loss = measurement_loss + regularization
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                identity_delta.clamp_(-4.0, 4.0)
                if scale_delta is not None:
                    if self.layer.identity_model_type == "soma":
                        scale_delta.clamp_(-0.4, 0.4)
                    else:
                        scale_delta.clamp_(-3.0, 3.0)
                log_global_scale.clamp_(-0.35, 0.35)
                if morph_coeffs is not None:
                    morph_coeffs.clamp_(-20.0, 20.0)
            loss_history.append(float(loss.detach().cpu()))
            if callback is not None:
                callback(step, loss.detach(), achieved)

        identity, scales, global_scale, offsets = current_parameters()
        self.layer.prepare_identity(
            identity,
            scales,
            repose_to_bind_pose=False,
            global_scale=global_scale,
            rest_shape_offsets=offsets,
        )
        achieved = self.measurer.measure_prepared_layer(self.layer, names=active_names)
        achieved_detached = {name: value.detach().clone() for name, value in achieved.items()}
        residuals = {
            name: achieved_detached[name] - target_tensors[name].detach()
            for name in active_names
        }
        return MeasurementFitResult(
            identity_coeffs=identity.detach().clone(),
            scale_params=None if scales is None else scales.detach().clone(),
            global_scale=global_scale.detach().clone(),
            morph_coeffs=None if morph_coeffs is None else morph_coeffs.detach().clone(),
            achieved=achieved_detached,
            residuals=residuals,
            loss_history=tuple(loss_history),
        )


__all__ = ["MeasurementFitResult", "SOMAMeasurementFitter"]

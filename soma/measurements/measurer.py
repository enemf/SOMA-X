# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SOMA-topology implementation of the 66-value tailoring measurement contract."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import torch
import torch.nn as nn

from .catalog import MEASUREMENT_BY_NAME, MEASUREMENT_NAMES
from .geometry import (
    angle_to_horizontal_degrees,
    point_to_line_distance,
    signed_sagittal_angle_degrees,
    soft_band_extent,
    soft_band_point,
    soft_tape_circumference,
    soft_vertical_surface_path,
)

_MASK_JOINT_PREFIXES = {
    "torso": (
        "Root",
        "Hips",
        "Spine1",
        "Spine2",
        "Chest",
        "LeftChestToShoulder",
        "RightChestToShoulder",
        "LeftChestToHip",
        "RightChestToHip",
    ),
    "neck": ("Neck1", "Neck2"),
    "left_arm": ("LeftArm", "LeftForeArm"),
    "right_arm": ("RightArm", "RightForeArm"),
    "left_leg": ("LeftLeg", "LeftShin", "LeftFoot"),
    "right_leg": ("RightLeg", "RightShin", "RightFoot"),
    "hips": (
        "Hips",
        "Spine1",
        "LeftChestToHip",
        "RightChestToHip",
        "LeftLeg",
        "RightLeg",
    ),
}


def _indices_for_prefixes(all_names: Sequence[str], prefixes: Sequence[str]) -> list[int]:
    indices = [
        index
        for index, name in enumerate(all_names)
        if any(str(name).startswith(prefix) for prefix in prefixes)
    ]
    missing = [
        prefix for prefix in prefixes if not any(str(name).startswith(prefix) for name in all_names)
    ]
    if missing:
        raise ValueError(f"SOMA rig is missing measurement joint prefixes: {missing}")
    return indices


def _skin_weight_mask(
    skinning_weights: torch.Tensor,
    joint_names: Sequence[str],
    selected_prefixes: Sequence[str],
    *,
    threshold: float,
) -> torch.Tensor:
    indices = _indices_for_prefixes(joint_names, selected_prefixes)
    influence = skinning_weights[:, indices].sum(dim=-1)
    mask = influence > threshold
    if int(mask.sum()) < 8:
        # Some low-LOD or imported rigs distribute every influence very thinly.
        # Retain a deterministic topological mask rather than failing later inside
        # a tape measurement with a cryptic softmax error.
        keep = min(max(32, skinning_weights.shape[0] // 100), skinning_weights.shape[0])
        top = torch.topk(influence, k=keep).indices
        mask = torch.zeros_like(influence, dtype=torch.bool)
        mask[top] = True
    return mask


class SOMATailorMeasurer(nn.Module):
    """Differentiably re-measure a SOMA body using the 66-value catalog.

    Construct with :meth:`from_layer` so the measurement masks are derived from the
    layer's skinning weights rather than from model-specific vertex IDs.  This keeps
    the implementation usable with MHR, Anny, SOMA PCA, and every supported LOD.

    The current algorithms are a geometry-complete engineering baseline: every
    catalog key returns a value and participates in autograd.  They still require
    scan-based calibration before their numbers should be treated as ISO-certified.
    """

    def __init__(
        self,
        masks: Mapping[str, torch.Tensor],
        public_joint_names: Sequence[str],
        *,
        length_to_cm: float = 100.0,
        band_width: float = 0.015,
        support_temperature: float = 0.004,
        num_tape_samples: int = 96,
    ) -> None:
        super().__init__()
        if length_to_cm <= 0:
            raise ValueError("length_to_cm must be positive")
        self.public_joint_names = tuple(str(name) for name in public_joint_names)
        self._joint_index = {name: index for index, name in enumerate(self.public_joint_names)}
        for required in (
            "Hips",
            "Spine1",
            "Spine2",
            "Chest",
            "Neck1",
            "Neck2",
            "Head",
            "LeftArm",
            "LeftForeArm",
            "LeftHand",
            "RightArm",
            "RightForeArm",
            "RightHand",
            "LeftLeg",
            "LeftShin",
            "LeftFoot",
            "RightLeg",
            "RightShin",
            "RightFoot",
        ):
            if required not in self._joint_index:
                raise ValueError(f"public SOMA skeleton is missing joint {required!r}")
        for name in (
            "whole",
            "torso",
            "neck",
            "left_arm",
            "right_arm",
            "left_leg",
            "right_leg",
            "hips",
            "torso_left",
            "torso_right",
        ):
            if name not in masks:
                raise ValueError(f"missing anatomical vertex mask {name!r}")
            self.register_buffer(f"mask_{name}", masks[name].to(dtype=torch.bool), persistent=True)
        self.length_to_cm = float(length_to_cm)
        self.band_width = float(band_width)
        self.support_temperature = float(support_temperature)
        self.num_tape_samples = int(num_tape_samples)

    @classmethod
    def from_layer(
        cls,
        layer,
        *,
        influence_threshold: float = 0.02,
        band_width_cm: float = 1.5,
        support_temperature_cm: float = 0.4,
        num_tape_samples: int = 96,
    ) -> SOMATailorMeasurer:
        """Build topology masks and unit settings from a :class:`SOMALayer`."""

        skinning_weights = layer.skinning_weights.detach()
        target_joint_names = tuple(str(name) for name in layer.target_joint_names)
        masks = {
            name: _skin_weight_mask(
                skinning_weights,
                target_joint_names,
                joint_names,
                threshold=influence_threshold,
            )
            for name, joint_names in _MASK_JOINT_PREFIXES.items()
        }
        masks["whole"] = torch.ones(
            skinning_weights.shape[0], dtype=torch.bool, device=skinning_weights.device
        )
        reference_vertices = layer.bind_shape.detach()
        neck_half_width = torch.quantile(reference_vertices[masks["neck"], 0].abs(), 0.8)
        masks["neck"] = masks["neck"] & (reference_vertices[:, 0].abs() <= neck_half_width)
        masks["torso_left"] = masks["torso"] & (reference_vertices[:, 0] >= 0)
        masks["torso_right"] = masks["torso"] & (reference_vertices[:, 0] <= 0)

        meters_per_unit = float(layer.output_unit.meters_per_unit)
        length_to_cm = meters_per_unit * 100.0
        cm_to_output_unit = 0.01 / meters_per_unit
        return cls(
            masks,
            layer.public_joint_names,
            length_to_cm=length_to_cm,
            band_width=band_width_cm * cm_to_output_unit,
            support_temperature=support_temperature_cm * cm_to_output_unit,
            num_tape_samples=num_tape_samples,
        ).to(layer.device)

    def _mask(self, name: str) -> torch.Tensor:
        return getattr(self, f"mask_{name}")

    def _joint(self, joints: torch.Tensor, name: str) -> torch.Tensor:
        return joints[:, self._joint_index[name]]

    def _up(self, vertices: torch.Tensor) -> torch.Tensor:
        result = torch.zeros(vertices.shape[0], 3, dtype=vertices.dtype, device=vertices.device)
        result[:, 1] = 1.0
        return result

    def _axis(self, vertices: torch.Tensor, index: int, sign: float = 1.0) -> torch.Tensor:
        result = torch.zeros(vertices.shape[0], 3, dtype=vertices.dtype, device=vertices.device)
        result[:, index] = sign
        return result

    def _tape(
        self,
        vertices: torch.Tensor,
        mask_name: str,
        center: torch.Tensor,
        axis: torch.Tensor,
        *,
        radial_limit: float | torch.Tensor | None = None,
    ):
        return soft_tape_circumference(
            vertices,
            self._mask(mask_name),
            center,
            axis,
            band_width=self.band_width,
            support_temperature=self.support_temperature,
            front_temperature=max(self.band_width * 0.6, 1e-6),
            num_samples=self.num_tape_samples,
            radial_limit=radial_limit,
        )

    def _limb_tape(
        self,
        vertices: torch.Tensor,
        joints: torch.Tensor,
        side: str,
        start_joint: str,
        end_joint: str,
        fraction: float,
    ):
        start = self._joint(joints, f"{side}{start_joint}")
        end = self._joint(joints, f"{side}{end_joint}")
        center = torch.lerp(start, end, fraction)
        radial_fraction = {
            "Arm": 0.36,
            "ForeArm": 0.32,
            "Leg": 0.36,
            "Shin": 0.28,
        }[start_joint]
        radial_limit = torch.linalg.vector_norm(end - start, dim=-1) * radial_fraction
        return self._tape(
            vertices,
            f"{side.lower()}_{'arm' if start_joint in {'Arm', 'ForeArm'} else 'leg'}",
            center,
            end - start,
            radial_limit=radial_limit,
        )

    def _surface_point(
        self,
        vertices: torch.Tensor,
        mask_name: str,
        center: torch.Tensor,
        direction: torch.Tensor,
    ) -> torch.Tensor:
        return soft_band_point(
            vertices,
            self._mask(mask_name),
            center,
            self._up(vertices),
            direction,
            band_width=self.band_width,
            temperature=self.support_temperature,
        )

    def measure_prepared_layer(
        self, layer, names: Iterable[str] | None = None
    ) -> dict[str, torch.Tensor]:
        """Measure the rest shape cached by ``layer.prepare_identity``."""

        if layer._cached_rest_shape is None or layer._cached_bind_transforms_world is None:
            raise RuntimeError("No cached SOMA identity. Call layer.prepare_identity() first.")
        public_bind = layer.public_bind_transforms_world(layer._cached_bind_transforms_world)
        joints = public_bind[..., :3, 3]
        return self(layer._cached_rest_shape, joints, names=names)

    def forward(
        self,
        vertices: torch.Tensor,
        joints: torch.Tensor,
        *,
        names: Iterable[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return requested measurements for a rest or naturally posed SOMA body.

        ``joints`` must contain the 78 public joints including virtual ``Root`` and
        be expressed in the same unit and coordinate frame as ``vertices``.
        """

        if vertices.ndim != 3 or vertices.shape[-1] != 3:
            raise ValueError("vertices must have shape (B, V, 3)")
        if joints.shape != (vertices.shape[0], len(self.public_joint_names), 3):
            raise ValueError(
                "joints must have shape "
                f"(B, {len(self.public_joint_names)}, 3), got {tuple(joints.shape)}"
            )
        requested = MEASUREMENT_NAMES if names is None else tuple(names)
        unknown = sorted(set(requested) - set(MEASUREMENT_BY_NAME))
        if unknown:
            raise KeyError(f"Unknown measurements: {unknown}")

        up = self._up(vertices)
        x_axis = self._axis(vertices, 0)
        z_front = self._axis(vertices, 2)
        cm = self.length_to_cm

        hips = self._joint(joints, "Hips")
        spine1 = self._joint(joints, "Spine1")
        spine2 = self._joint(joints, "Spine2")
        chest = self._joint(joints, "Chest")
        neck1 = self._joint(joints, "Neck1")
        head = self._joint(joints, "Head")
        left_arm = self._joint(joints, "LeftArm")
        left_elbow = self._joint(joints, "LeftForeArm")
        left_wrist = self._joint(joints, "LeftHand")
        right_arm = self._joint(joints, "RightArm")
        right_elbow = self._joint(joints, "RightForeArm")
        right_wrist = self._joint(joints, "RightHand")
        left_leg = self._joint(joints, "LeftLeg")
        left_knee = self._joint(joints, "LeftShin")
        left_ankle = self._joint(joints, "LeftFoot")
        right_leg = self._joint(joints, "RightLeg")
        right_knee = self._joint(joints, "RightShin")
        right_ankle = self._joint(joints, "RightFoot")

        def torso_center(point):
            return torch.stack(
                (torch.zeros_like(point[:, 0]), point[:, 1], point[:, 2]), dim=-1
            )

        neck_center = torso_center(neck1)
        high_bust_center = torso_center(torch.lerp(chest, neck1, 0.55))
        bust_center = torso_center(torch.lerp(chest, neck1, 0.28))
        underbust_center = torso_center(torch.lerp(spine2, chest, 0.82))
        waist_center = torso_center(spine1)
        abdomen_center = torso_center(torch.lerp(hips, spine1, 0.18))
        high_hip_center = torso_center(torch.lerp(hips, 0.5 * (left_leg + right_leg), 0.35))
        seat_center = torso_center(0.5 * (left_leg + right_leg))
        shoulder_center = torso_center(torch.lerp(chest, neck1, 0.82))

        neck_tape = self._tape(vertices, "neck", neck_center, up)
        shoulder_tape = self._tape(vertices, "torso", shoulder_center, up)
        high_bust_tape = self._tape(vertices, "torso", high_bust_center, up)
        bust_tape = self._tape(vertices, "torso", bust_center, up)
        underbust_tape = self._tape(vertices, "torso", underbust_center, up)
        waist_tape = self._tape(vertices, "torso", waist_center, up)
        abdomen_tape = self._tape(vertices, "torso", abdomen_center, up)
        high_hip_tape = self._tape(vertices, "hips", high_hip_center, up)
        seat_tape = self._tape(vertices, "hips", seat_center, up)

        left_armscye = self._limb_tape(vertices, joints, "Left", "Arm", "ForeArm", 0.08)
        right_armscye = self._limb_tape(vertices, joints, "Right", "Arm", "ForeArm", 0.08)
        left_biceps = self._limb_tape(vertices, joints, "Left", "Arm", "ForeArm", 0.32)
        right_biceps = self._limb_tape(vertices, joints, "Right", "Arm", "ForeArm", 0.32)
        left_elbow_tape = self._limb_tape(vertices, joints, "Left", "Arm", "ForeArm", 0.94)
        right_elbow_tape = self._limb_tape(vertices, joints, "Right", "Arm", "ForeArm", 0.94)
        left_forearm_tape = self._limb_tape(vertices, joints, "Left", "ForeArm", "Hand", 0.38)
        right_forearm_tape = self._limb_tape(vertices, joints, "Right", "ForeArm", "Hand", 0.38)
        left_wrist_tape = self._limb_tape(vertices, joints, "Left", "ForeArm", "Hand", 0.90)
        right_wrist_tape = self._limb_tape(vertices, joints, "Right", "ForeArm", "Hand", 0.90)

        left_thigh = self._limb_tape(vertices, joints, "Left", "Leg", "Shin", 0.23)
        right_thigh = self._limb_tape(vertices, joints, "Right", "Leg", "Shin", 0.23)
        left_knee_tape = self._limb_tape(vertices, joints, "Left", "Leg", "Shin", 0.94)
        right_knee_tape = self._limb_tape(vertices, joints, "Right", "Leg", "Shin", 0.94)
        left_calf = self._limb_tape(vertices, joints, "Left", "Shin", "Foot", 0.42)
        right_calf = self._limb_tape(vertices, joints, "Right", "Shin", "Foot", 0.42)
        left_ankle_tape = self._limb_tape(vertices, joints, "Left", "Shin", "Foot", 0.88)
        right_ankle_tape = self._limb_tape(vertices, joints, "Right", "Shin", "Foot", 0.88)

        def mean(left, right):
            return 0.5 * (left + right)

        left_arm_upper = torch.linalg.vector_norm(left_elbow - left_arm, dim=-1)
        right_arm_upper = torch.linalg.vector_norm(right_elbow - right_arm, dim=-1)
        left_arm_full = left_arm_upper + torch.linalg.vector_norm(left_wrist - left_elbow, dim=-1)
        right_arm_full = right_arm_upper + torch.linalg.vector_norm(right_wrist - right_elbow, dim=-1)
        left_leg_full = torch.linalg.vector_norm(left_knee - left_leg, dim=-1) + torch.linalg.vector_norm(
            left_ankle - left_knee, dim=-1
        )
        right_leg_full = torch.linalg.vector_norm(
            right_knee - right_leg, dim=-1
        ) + torch.linalg.vector_norm(right_ankle - right_knee, dim=-1)

        left_hps = torch.lerp(neck1, left_arm, 0.42)
        right_hps = torch.lerp(neck1, right_arm, 0.42)
        waist_front = self._surface_point(vertices, "torso", waist_center, z_front)
        waist_back = self._surface_point(vertices, "torso", waist_center, -z_front)
        underbust_front = self._surface_point(vertices, "torso", underbust_center, z_front)
        left_bust_point = self._surface_point(vertices, "torso_left", bust_center, z_front)
        right_bust_point = self._surface_point(vertices, "torso_right", bust_center, z_front)
        bust_midpoint = 0.5 * (left_bust_point + right_bust_point)
        seat_front = self._surface_point(vertices, "hips", seat_center, z_front)
        seat_back = self._surface_point(vertices, "hips", seat_center, -z_front)
        high_hip_back = self._surface_point(vertices, "hips", high_hip_center, -z_front)

        hps_to_waist_front = mean(
            soft_vertical_surface_path(
                vertices,
                self._mask("torso"),
                left_hps,
                waist_front,
                front=True,
                band_width=self.band_width,
                support_temperature=self.support_temperature,
            ),
            soft_vertical_surface_path(
                vertices,
                self._mask("torso"),
                right_hps,
                waist_front,
                front=True,
                band_width=self.band_width,
                support_temperature=self.support_temperature,
            ),
        )
        hps_to_waist_back = mean(
            soft_vertical_surface_path(
                vertices,
                self._mask("torso"),
                left_hps,
                waist_back,
                front=False,
                band_width=self.band_width,
                support_temperature=self.support_temperature,
            ),
            soft_vertical_surface_path(
                vertices,
                self._mask("torso"),
                right_hps,
                waist_back,
                front=False,
                band_width=self.band_width,
                support_temperature=self.support_temperature,
            ),
        )

        crotch = 0.5 * (left_leg + right_leg)
        cross_front = torch.linalg.vector_norm(waist_front - crotch, dim=-1)
        cross_back = torch.linalg.vector_norm(waist_back - crotch, dim=-1)
        floor_y = vertices[..., 1].amin(dim=-1)
        shoulder_left_angle = angle_to_horizontal_degrees(left_arm - neck1)
        shoulder_right_angle = angle_to_horizontal_degrees(right_arm - neck1)

        torso_depth = soft_band_extent(
            vertices,
            self._mask("torso"),
            bust_center,
            up,
            z_front,
            band_width=self.band_width,
            temperature=self.support_temperature,
        ).clamp_min(1e-6)
        abdomen_front = self._surface_point(vertices, "torso", abdomen_center, z_front)
        seat_depth = torch.linalg.vector_norm(seat_front - seat_back, dim=-1).clamp_min(1e-6)

        values: dict[str, torch.Tensor] = {
            "stature_cm": (vertices[..., 1].amax(dim=-1) - floor_y) * cm,
            "neck_circumference_cm": neck_tape.perimeter * cm,
            "shoulder_to_shoulder_cm": shoulder_tape.back_arc * cm,
            "across_front_cm": high_bust_tape.front_arc * cm,
            "across_back_cm": high_bust_tape.back_arc * cm,
            "armscye_depth_cm": (0.5 * (left_arm[:, 1] + right_arm[:, 1]) - waist_center[:, 1]) * cm,
            "armscye_circumference_cm": mean(
                left_armscye.perimeter, right_armscye.perimeter
            )
            * cm,
            "high_bust_circumference_cm": high_bust_tape.perimeter * cm,
            "chest_bust_circumference_cm": bust_tape.perimeter * cm,
            "underbust_circumference_cm": underbust_tape.perimeter * cm,
            "waist_circumference_cm": waist_tape.perimeter * cm,
            "abdomen_circumference_cm": abdomen_tape.perimeter * cm,
            "high_hip_circumference_cm": high_hip_tape.perimeter * cm,
            "seat_circumference_cm": seat_tape.perimeter * cm,
            "hps_to_waist_front_cm": hps_to_waist_front * cm,
            "hps_to_waist_back_cm": hps_to_waist_back * cm,
            "waist_to_armpit_cm": (
                0.5 * (left_arm[:, 1] + right_arm[:, 1]) - waist_center[:, 1]
            ).abs()
            * cm,
            "waist_to_hips_cm": (waist_center[:, 1] - seat_center[:, 1]).abs() * cm,
            "shoulder_to_elbow_cm": mean(left_arm_upper, right_arm_upper) * cm,
            "shoulder_to_wrist_cm": mean(left_arm_full, right_arm_full) * cm,
            "biceps_circumference_cm": mean(left_biceps.perimeter, right_biceps.perimeter) * cm,
            "wrist_circumference_cm": mean(
                left_wrist_tape.perimeter, right_wrist_tape.perimeter
            )
            * cm,
            "cross_seam_cm": (cross_front + cross_back) * cm,
            "crotch_depth_cm": (waist_center[:, 1] - crotch[:, 1]).abs() * cm,
            "waist_to_floor_cm": (waist_center[:, 1] - floor_y).abs() * cm,
            "inseam_cm": (crotch[:, 1] - floor_y).abs() * cm,
            "waist_to_knee_cm": (
                waist_center[:, 1] - 0.5 * (left_knee[:, 1] + right_knee[:, 1])
            ).abs()
            * cm,
            "upper_leg_circumference_cm": mean(left_thigh.perimeter, right_thigh.perimeter)
            * cm,
            "knee_circumference_cm": mean(
                left_knee_tape.perimeter, right_knee_tape.perimeter
            )
            * cm,
            "calf_circumference_cm": mean(left_calf.perimeter, right_calf.perimeter) * cm,
            "ankle_circumference_cm": mean(
                left_ankle_tape.perimeter, right_ankle_tape.perimeter
            )
            * cm,
            "shoulder_slope_deg": mean(shoulder_left_angle, shoulder_right_angle),
            "bust_front_cm": bust_tape.front_arc * cm,
            "high_bust_front_cm": high_bust_tape.front_arc * cm,
            "front_waist_arc_cm": waist_tape.front_arc * cm,
            "back_waist_arc_cm": waist_tape.back_arc * cm,
            "front_seat_arc_cm": seat_tape.front_arc * cm,
            "back_seat_arc_cm": seat_tape.back_arc * cm,
            "front_shoulder_to_shoulder_cm": shoulder_tape.front_arc * cm,
            "back_shoulder_to_shoulder_cm": shoulder_tape.back_arc * cm,
            "bust_span_cm": (left_bust_point[:, 0] - right_bust_point[:, 0]).abs() * cm,
            "hps_to_bust_cm": mean(
                torch.linalg.vector_norm(left_hps - left_bust_point, dim=-1),
                torch.linalg.vector_norm(right_hps - right_bust_point, dim=-1),
            )
            * cm,
            "bust_point_to_underbust_cm": torch.linalg.vector_norm(
                bust_midpoint - underbust_front, dim=-1
            )
            * cm,
            "waist_to_underbust_cm": (underbust_center[:, 1] - waist_center[:, 1]).abs() * cm,
            "across_bust_cm": soft_band_extent(
                vertices,
                self._mask("torso"),
                bust_center,
                up,
                x_axis,
                band_width=self.band_width,
                temperature=self.support_temperature,
            )
            * cm,
            "center_front_to_waist_cm": soft_vertical_surface_path(
                vertices,
                self._mask("torso"),
                torso_center(neck1),
                waist_front,
                front=True,
                band_width=self.band_width,
                support_temperature=self.support_temperature,
            )
            * cm,
            "center_back_to_waist_cm": soft_vertical_surface_path(
                vertices,
                self._mask("torso"),
                torso_center(neck1),
                waist_back,
                front=False,
                band_width=self.band_width,
                support_temperature=self.support_temperature,
            )
            * cm,
            "shoulder_length_cm": mean(
                torch.linalg.vector_norm(left_arm - neck1, dim=-1),
                torch.linalg.vector_norm(right_arm - neck1, dim=-1),
            )
            * cm,
            "cross_seam_front_cm": cross_front * cm,
            "waist_to_seat_cm": (waist_center[:, 1] - seat_center[:, 1]).abs() * cm,
            "waist_to_upper_leg_cm": (
                waist_center[:, 1] - 0.5 * (left_leg[:, 1] + right_leg[:, 1])
            ).abs()
            * cm,
            "elbow_circumference_cm": mean(
                left_elbow_tape.perimeter, right_elbow_tape.perimeter
            )
            * cm,
            "forearm_circumference_cm": mean(
                left_forearm_tape.perimeter, right_forearm_tape.perimeter
            )
            * cm,
            "shoulder_slope_left_deg": shoulder_left_angle,
            "shoulder_slope_right_deg": shoulder_right_angle,
            "shoulder_height_asymmetry_cm": (left_arm[:, 1] - right_arm[:, 1]) * cm,
            "forward_head_angle_deg": signed_sagittal_angle_degrees(head - chest),
            "torso_lean_angle_deg": signed_sagittal_angle_degrees(chest - hips),
            "shoulder_protraction_score": (
                0.5 * (left_arm[:, 2] + right_arm[:, 2]) - chest[:, 2]
            )
            / torso_depth,
            "upper_back_curvature_score": point_to_line_distance(spine2, spine1, neck1)
            / torch.linalg.vector_norm(neck1 - spine1, dim=-1).clamp_min(1e-6),
            "pelvic_tilt_deg": signed_sagittal_angle_degrees(
                hips - 0.5 * (left_leg + right_leg)
            ),
            "abdomen_profile_score": (abdomen_front[:, 2] - waist_front[:, 2]) / torso_depth,
            "seat_profile_score": (high_hip_back[:, 2] - seat_back[:, 2]) / seat_depth,
            "arm_pitch_deg": mean(
                signed_sagittal_angle_degrees(left_elbow - left_arm),
                signed_sagittal_angle_degrees(right_elbow - right_arm),
            ),
            "arm_length_delta_cm": (right_arm_full - left_arm_full) * cm,
            "leg_length_alignment_score": mean(
                point_to_line_distance(left_knee, left_leg, left_ankle)
                / left_leg_full.clamp_min(1e-6),
                point_to_line_distance(right_knee, right_leg, right_ankle)
                / right_leg_full.clamp_min(1e-6),
            ),
        }
        if set(values) != set(MEASUREMENT_NAMES):  # pragma: no cover - contract guard
            missing = sorted(set(MEASUREMENT_NAMES) - set(values))
            extra = sorted(set(values) - set(MEASUREMENT_NAMES))
            raise RuntimeError(f"Measurement implementation mismatch; missing={missing}, extra={extra}")
        return {name: values[name] for name in requested}


__all__ = ["SOMATailorMeasurer"]

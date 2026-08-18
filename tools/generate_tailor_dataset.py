# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a validated population using all neutral tailoring controls."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soma import (  # noqa: E402
    MEASUREMENT_BY_NAME,
    MEASUREMENT_NAMES,
    NEUTRAL_CONTROL_NAMES,
    POSE_MEASUREMENT_NAMES,
    SOMALayer,
    SOMATailorMeasurer,
    build_hybrid_measurement_controller,
)
from tools.generate_tailor_population import (  # noqa: E402
    PALETTE,
    _annotate_view,
    _camera_poses,
)
from tools.vis_pyrender import MeshRenderer  # noqa: E402

KEY_MEASUREMENTS = (
    "stature_cm",
    "neck_circumference_cm",
    "shoulder_to_shoulder_cm",
    "chest_bust_circumference_cm",
    "waist_circumference_cm",
    "seat_circumference_cm",
    "biceps_circumference_cm",
    "upper_leg_circumference_cm",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("assets"))
    parser.add_argument("--output-dir", type=Path, default=Path("out/tailor_dataset_1000"))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--lod", choices=("mid", "low"), default="low")
    parser.add_argument("--tape-samples", type=int, default=24)
    parser.add_argument("--preview-count", type=int, default=64)
    parser.add_argument("--preview-size", type=int, default=300)
    parser.add_argument("--control-strength", type=float, default=0.65)
    return parser.parse_args()


def _sampling_std(name: str) -> float:
    definition = MEASUREMENT_BY_NAME[name]
    if name == "stature_cm":
        return 0.0
    if definition.unit == "score":
        return 0.07
    if "arm_length_delta" in name:
        return 0.7
    if "circumference" in name:
        if any(token in name for token in ("chest", "bust", "waist", "abdomen", "hip", "seat")):
            return 3.5
        return 1.8
    if any(token in name for token in ("_arc_", "across_", "bust_front", "bust_span")):
        return 1.5
    if "shoulder_to_shoulder" in name:
        return 1.8
    if any(token in name for token in ("floor", "inseam", "wrist", "elbow")):
        return 2.0
    return 1.3


def _sample_batch(
    rng: np.random.Generator,
    batch_size: int,
    controller,
    *,
    strength: float,
) -> tuple[torch.Tensor, ...]:
    identity = rng.normal(0.0, 0.60, size=(batch_size, 45)).astype(np.float32)
    identity[:, 20:40] *= 0.65
    identity[:, 40:] *= 0.35
    identity[:, :20] = np.clip(identity[:, :20], -2.2, 2.2)
    identity[:, 20:40] = np.clip(identity[:, 20:40], -1.4, 1.4)
    identity[:, 40:] = np.clip(identity[:, 40:], -0.7, 0.7)
    scales = np.clip(rng.normal(0.0, 0.035, size=(batch_size, 68)).astype(np.float32), -0.12, 0.12)
    bone = np.clip(rng.normal(0.0, 0.08, size=(batch_size, 6)).astype(np.float32), -0.24, 0.24)
    target_stature = np.clip(rng.normal(174.0, 11.5, size=batch_size), 150.0, 200.0).astype(
        np.float32
    )
    control_stds = np.asarray([_sampling_std(name) for name in controller.control_names])
    control_deltas = rng.normal(0.0, control_stds, size=(batch_size, controller.num_controls))
    control_deltas = np.clip(control_deltas, -2.4 * control_stds, 2.4 * control_stds)
    control_deltas *= strength
    stature_index = controller.control_names.index("stature_cm")
    reference_stature = float(controller.reference_values[stature_index].detach().cpu())
    control_deltas[:, stature_index] = target_stature - reference_stature

    device = controller.reference_values.device
    control_tensor = torch.as_tensor(control_deltas, device=device, dtype=torch.float32)
    control_tensor = controller.enforce_consistency(control_tensor)
    output = controller(control_tensor, enforce_consistency=False)
    identity_tensor = torch.as_tensor(identity, device=device) + output.identity_delta
    identity_tensor[:, :20].clamp_(-2.6, 2.6)
    identity_tensor[:, 20:40].clamp_(-1.6, 1.6)
    identity_tensor[:, 40:].clamp_(-0.8, 0.8)
    scale_tensor = (torch.as_tensor(scales, device=device) + output.scale_delta).clamp(-0.28, 0.28)
    bone_tensor = (torch.as_tensor(bone, device=device) + output.bone_length_flexibles_delta).clamp(
        -0.45, 0.45
    )
    global_scale = output.global_scale.clamp(0.82, 1.22)
    offsets = output.rest_shape_offsets
    maximum_offset = torch.linalg.vector_norm(offsets, dim=-1).amax(dim=1)
    attenuation = (0.035 / maximum_offset.clamp_min(0.035)).clamp_max(1.0)
    offsets = offsets * attenuation[:, None, None]
    return (
        identity_tensor,
        scale_tensor,
        bone_tensor,
        global_scale,
        offsets,
        control_tensor,
        torch.as_tensor(target_stature, device=device),
        attenuation,
    )


def _prepare_at_stature(
    layer,
    identity: torch.Tensor,
    scales: torch.Tensor,
    bone: torch.Tensor,
    global_scale: torch.Tensor,
    offsets: torch.Tensor,
    target_stature: torch.Tensor,
) -> torch.Tensor:
    result = global_scale
    with torch.no_grad():
        for _ in range(2):
            layer.prepare_identity(
                identity,
                scales,
                repose_to_bind_pose=False,
                global_scale=result,
                kwargs={"bone_length_flexibles": bone},
                rest_shape_offsets=offsets,
            )
            y_values = layer._cached_rest_shape[..., 1]
            stature = (y_values.amax(dim=1) - y_values.amin(dim=1)) * 100.0
            result = result * target_stature / stature.clamp_min(1e-6)
        layer.prepare_identity(
            identity,
            scales,
            repose_to_bind_pose=False,
            global_scale=result,
            kwargs={"bone_length_flexibles": bone},
            rest_shape_offsets=offsets,
        )
    return result


def _valid_candidates(
    vertices: np.ndarray,
    measurements: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    measurement_index = {name: index for index, name in enumerate(MEASUREMENT_NAMES)}
    finite = np.isfinite(vertices).all(axis=(1, 2)) & np.isfinite(measurements).all(axis=1)
    v0 = vertices[:, faces[:, 0]]
    v1 = vertices[:, faces[:, 1]]
    v2 = vertices[:, faces[:, 2]]
    double_areas = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    geometry = (double_areas > 1e-9).mean(axis=1) > 0.999

    def values(name: str) -> np.ndarray:
        return measurements[:, measurement_index[name]]

    plausible = (
        (values("stature_cm") >= 149.5)
        & (values("stature_cm") <= 200.5)
        & (values("neck_circumference_cm") >= 25.0)
        & (values("neck_circumference_cm") <= 80.0)
        & (values("shoulder_to_shoulder_cm") >= 32.0)
        & (values("shoulder_to_shoulder_cm") <= 85.0)
        & (values("chest_bust_circumference_cm") >= 65.0)
        & (values("chest_bust_circumference_cm") <= 175.0)
        & (values("waist_circumference_cm") >= 50.0)
        & (values("waist_circumference_cm") <= 165.0)
        & (values("seat_circumference_cm") >= 65.0)
        & (values("seat_circumference_cm") <= 185.0)
        & (values("biceps_circumference_cm") >= 15.0)
        & (values("biceps_circumference_cm") <= 85.0)
        & (values("upper_leg_circumference_cm") >= 28.0)
        & (values("upper_leg_circumference_cm") <= 115.0)
    )
    chest = values("chest_bust_circumference_cm").clip(min=1e-6)
    waist = values("waist_circumference_cm").clip(min=1e-6)
    ratios = (
        (waist / chest >= 0.52)
        & (waist / chest <= 1.38)
        & (values("seat_circumference_cm") / waist >= 0.62)
        & (values("seat_circumference_cm") / waist <= 1.65)
    )
    accepted = finite & geometry & plausible & ratios
    reasons = []
    for index in range(len(accepted)):
        failed = []
        if not finite[index]:
            failed.append("non_finite")
        if not geometry[index]:
            failed.append("degenerate_faces")
        if not plausible[index]:
            failed.append("measurement_bounds")
        if not ratios[index]:
            failed.append("body_ratios")
        reasons.append("accepted" if not failed else "+".join(failed))
    return accepted, reasons


def _mesh_color(index: int) -> np.ndarray:
    return np.asarray(PALETTE[index % len(PALETTE)], dtype=np.uint8)


def _save_mesh(path: Path, vertices: np.ndarray, faces: np.ndarray, index: int) -> None:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.visual.vertex_colors = np.tile(_mesh_color(index), (len(vertices), 1))
    mesh.export(path)


def _contact_sheet(images: list[Image.Image], path: Path, *, columns: int = 8) -> None:
    tile_width = 260
    tile_height = int(images[0].height * tile_width / images[0].width)
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), (232, 235, 240))
    for index, image in enumerate(images):
        tile = image.resize((tile_width, tile_height), Image.Resampling.LANCZOS)
        sheet.paste(tile, ((index % columns) * tile_width, (index // columns) * tile_height))
    sheet.save(path, optimize=True)


def _statistics(
    names: tuple[str, ...],
    values: np.ndarray,
) -> dict[str, dict[str, float | int | str]]:
    result = {}
    for index, name in enumerate(names):
        column = values[:, index]
        result[name] = {
            "unit": MEASUREMENT_BY_NAME[name].unit,
            "min": float(column.min()),
            "max": float(column.max()),
            "mean": float(column.mean()),
            "std": float(column.std()),
            "unique_rounded_1e-4": int(len(np.unique(np.round(column, 4)))),
        }
    return result


def _write_csv(
    path: Path, identifiers: list[str], names: tuple[str, ...], values: np.ndarray
) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model_id", *names])
        for model_id, row in zip(identifiers, values, strict=True):
            writer.writerow([model_id, *row.tolist()])


def _render_previews(
    output_dir: Path,
    preview_records: list[tuple[int, np.ndarray, dict[str, float]]],
    faces: np.ndarray,
    image_size: int,
) -> None:
    if not preview_records:
        return
    renderer = MeshRenderer(
        image_size=image_size,
        bg_color=(0.965, 0.972, 0.982, 1.0),
        focal_length=image_size * 1.72,
        light_intensity=4.5,
    )
    front_images = []
    side_images = []
    try:
        for model_index, vertices, measurements in preview_records:
            front_pose, side_pose = _camera_poses(vertices)
            color = tuple(channel / 255.0 for channel in _mesh_color(model_index))
            front = renderer.render(
                vertices,
                faces,
                mesh_color=color,
                cam_pose=front_pose,
                light_dir=np.array([-0.4, -0.6, -1.0], dtype=np.float32),
                roughness=0.72,
                base_color_factor=(0.96, 0.96, 0.96, 1.0),
            )
            side = renderer.render(
                vertices,
                faces,
                mesh_color=color,
                cam_pose=side_pose,
                light_dir=np.array([-1.0, -0.5, -0.25], dtype=np.float32),
                roughness=0.72,
                base_color_factor=(0.96, 0.96, 0.96, 1.0),
            )
            label = f"Synthetic {model_index:04d}"
            front_images.append(
                _annotate_view(front, index=model_index, label=label, measurements=measurements)
            )
            side_images.append(
                _annotate_view(side, index=model_index, label=label, measurements=measurements)
            )
    finally:
        renderer.delete()
    _contact_sheet(front_images, output_dir / "contact_sheet_front.png")
    _contact_sheet(side_images, output_dir / "contact_sheet_side.png")


def main() -> None:
    args = _parse_args()
    if args.count <= 0 or args.batch_size <= 0:
        raise SystemExit("count and batch-size must be positive")
    if args.control_strength <= 0:
        raise SystemExit("control-strength must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {args.output_dir.resolve()}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mesh_dir = args.output_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()

    layer = SOMALayer(
        data_root=args.data_root,
        lod=args.lod,
        device=device,
        identity_model_type="mhr",
        mode="dense",
        correctives_model_path=None,
    )
    measurer = SOMATailorMeasurer.from_layer(layer, num_tape_samples=args.tape_samples)
    controller, diagnostics = build_hybrid_measurement_controller(layer, measurer)
    controller.save(
        args.output_dir / "hybrid_controller.npz",
        metadata={"lod": args.lod, "tape_samples": args.tape_samples, "seed": args.seed},
    )
    faces = layer.faces.detach().cpu().numpy()
    np.savez_compressed(args.output_dir / "topology.npz", faces=faces)

    preview_target_count = min(args.preview_count, args.count)
    preview_targets = set(
        np.linspace(0, args.count - 1, preview_target_count, dtype=np.int64).tolist()
    )
    preview_records: list[tuple[int, np.ndarray, dict[str, float]]] = []
    identifiers: list[str] = []
    identity_rows = []
    scale_rows = []
    bone_rows = []
    global_rows = []
    control_rows = []
    measurement_rows = []
    attenuation_rows = []
    rejected_reasons: dict[str, int] = {}
    attempted = 0

    while len(identifiers) < args.count:
        batch_size = min(args.batch_size, args.count - len(identifiers) + 8)
        (
            identity,
            scales,
            bone,
            global_scale,
            offsets,
            control_deltas,
            target_stature,
            attenuation,
        ) = _sample_batch(
            rng,
            batch_size,
            controller,
            strength=args.control_strength,
        )
        final_global_scale = _prepare_at_stature(
            layer,
            identity,
            scales,
            bone,
            global_scale,
            offsets,
            target_stature,
        )
        with torch.no_grad():
            measured = measurer.measure_prepared_layer(layer)
        vertices_batch = layer._cached_rest_shape.detach().cpu().numpy()
        measurements_batch = np.stack(
            [measured[name].detach().cpu().numpy() for name in MEASUREMENT_NAMES], axis=1
        )
        accepted, reasons = _valid_candidates(vertices_batch, measurements_batch, faces)
        attempted += batch_size

        for batch_index in range(batch_size):
            if len(identifiers) >= args.count:
                break
            if not accepted[batch_index]:
                reason = reasons[batch_index]
                rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
                continue
            model_index = len(identifiers)
            model_id = f"model_{model_index:04d}"
            vertices = vertices_batch[batch_index]
            measurement_values = measurements_batch[batch_index]
            _save_mesh(mesh_dir / f"{model_id}.glb", vertices, faces, model_index)
            identifiers.append(model_id)
            identity_rows.append(identity[batch_index].detach().cpu().numpy())
            scale_rows.append(scales[batch_index].detach().cpu().numpy())
            bone_rows.append(bone[batch_index].detach().cpu().numpy())
            global_rows.append(float(final_global_scale[batch_index].detach().cpu()))
            control_rows.append(control_deltas[batch_index].detach().cpu().numpy())
            measurement_rows.append(measurement_values)
            attenuation_rows.append(float(attenuation[batch_index].detach().cpu()))
            if model_index in preview_targets:
                measurement_mapping = {
                    name: float(measurement_values[MEASUREMENT_NAMES.index(name)])
                    for name in KEY_MEASUREMENTS
                }
                preview_records.append((model_index, vertices.copy(), measurement_mapping))
        print(
            f"accepted {len(identifiers)}/{args.count} "
            f"(attempted {attempted}, rejected {attempted - len(identifiers)})",
            flush=True,
        )

    identity_array = np.stack(identity_rows)
    scale_array = np.stack(scale_rows)
    bone_array = np.stack(bone_rows)
    global_array = np.asarray(global_rows, dtype=np.float32)
    control_array = np.stack(control_rows)
    measurement_array = np.stack(measurement_rows)
    attenuation_array = np.asarray(attenuation_rows, dtype=np.float32)
    np.savez_compressed(
        args.output_dir / "parameters.npz",
        model_ids=np.asarray(identifiers),
        identity_coeffs=identity_array,
        scale_params=scale_array,
        bone_length_flexibles=bone_array,
        global_scale=global_array,
        control_names=np.asarray(NEUTRAL_CONTROL_NAMES),
        requested_control_deltas=control_array,
        measurement_names=np.asarray(MEASUREMENT_NAMES),
        achieved_measurements=measurement_array,
        surface_offset_attenuation=attenuation_array,
    )
    _write_csv(
        args.output_dir / "controls_55.csv",
        identifiers,
        NEUTRAL_CONTROL_NAMES,
        control_array,
    )
    _write_csv(
        args.output_dir / "measurements_66.csv",
        identifiers,
        MEASUREMENT_NAMES,
        measurement_array,
    )
    _render_previews(args.output_dir, preview_records, faces, args.preview_size)

    measurement_statistics = _statistics(MEASUREMENT_NAMES, measurement_array)
    control_statistics = _statistics(NEUTRAL_CONTROL_NAMES, control_array)
    neutral_measurement_indices = [MEASUREMENT_NAMES.index(name) for name in NEUTRAL_CONTROL_NAMES]
    neutral_stds = measurement_array[:, neutral_measurement_indices].std(axis=0)
    failed_variation = [
        name
        for name, std in zip(NEUTRAL_CONTROL_NAMES, neutral_stds, strict=True)
        if std < (0.002 if MEASUREMENT_BY_NAME[name].unit == "score" else 0.05)
    ]
    elapsed = time.perf_counter() - started
    rejected_count = sum(rejected_reasons.values())
    unused_valid_candidates = attempted - len(identifiers) - rejected_count
    quality_report = {
        "requested_count": args.count,
        "generated_count": len(identifiers),
        "attempted_count": attempted,
        "rejected_count": rejected_count,
        "rejected_reasons": rejected_reasons,
        "unused_valid_candidates": unused_valid_candidates,
        "mesh_topology": {
            "vertices_per_mesh": int(layer._cached_rest_shape.shape[1]),
            "faces_per_mesh": int(len(faces)),
            "template_watertight": bool(
                trimesh.Trimesh(
                    vertices=vertices_batch[0], faces=faces, process=False
                ).is_watertight
            ),
        },
        "all_55_controls_have_output_variation": not failed_variation,
        "controls_without_output_variation": failed_variation,
        "surface_offset_attenuation": {
            "min": float(attenuation_array.min()),
            "mean": float(attenuation_array.mean()),
            "fraction_attenuated": float((attenuation_array < 0.9999).mean()),
        },
        "elapsed_seconds": elapsed,
    }
    (args.output_dir / "statistics.json").write_text(
        json.dumps(
            {"measurements": measurement_statistics, "requested_controls": control_statistics},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "quality_report.json").write_text(
        json.dumps(quality_report, indent=2, sort_keys=True), encoding="utf-8"
    )
    manifest = {
        "generator": "SOMA-X MHR hybrid measurement controller",
        "seed": args.seed,
        "count": args.count,
        "device": device,
        "lod": args.lod,
        "tape_samples": args.tape_samples,
        "neutral_controls": len(NEUTRAL_CONTROL_NAMES),
        "excluded_pose_controls": list(POSE_MEASUREMENT_NAMES),
        "hybrid_channels": controller.num_channels,
        "effective_local_rank": diagnostics.effective_rank,
        "surface_directions": list(controller.surface_direction_names),
        "known_exact_dependencies": [list(group) for group in diagnostics.known_dependencies],
        "files": {
            "meshes": "meshes/model_0000.glb ... meshes/model_0999.glb",
            "parameters": "parameters.npz",
            "controls": "controls_55.csv",
            "measurements": "measurements_66.csv",
            "statistics": "statistics.json",
            "quality": "quality_report.json",
            "control_audit": "control_audit.json (created by tools/audit_tailor_controls.py)",
            "controller": "hybrid_controller.npz",
            "topology": "topology.npz",
        },
        "limitations": [
            "Static neutral meshes; GLB files do not include skinning.",
            "Measurement estimators are not calibrated against scan ground truth yet.",
            "Exact dependent controls are made algebraically consistent before inversion.",
        ],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    readme = f"""# Hybrid tailoring dataset ({args.count} bodies)

Generated from MHR through SOMA-X with all 55 non-pose tailoring controls enabled.

- `meshes/`: one static watertight GLB body per sample
- `parameters.npz`: MHR identity, scales, bone controls, 55 requested deltas, and 66 achieved values
- `controls_55.csv`: the consistent non-pose control vectors
- `measurements_66.csv`: re-measured output geometry and neutral configuration values
- `hybrid_controller.npz`: reproducible local inverse calibration
- `quality_report.json`: rejection, topology, attenuation, and coverage checks
- `control_audit.json`: measured positive/negative response for each of the 55 controls
- `statistics.json`: min/max/mean/std and rounded uniqueness for every value

The catalog contains exact algebraic dependencies, so it has 55 named controls but a smaller
independent local rank. Dependent inputs are kept consistent automatically. The measurement
estimator remains research code until it is calibrated against real scan/tape pairs.
"""
    (args.output_dir / "README.md").write_text(readme, encoding="utf-8")
    if failed_variation:
        raise RuntimeError(f"Some neutral controls did not vary in the output: {failed_variation}")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), **quality_report}, indent=2))


if __name__ == "__main__":
    main()

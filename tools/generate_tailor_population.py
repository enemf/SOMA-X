# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a deterministic, measurement-aware population of MHR-backed SOMA bodies."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soma import (  # noqa: E402
    MEASUREMENT_NAMES,
    SOMALayer,
    SOMATailorMeasurer,
    build_measurement_gradient_basis,
)
from tools.vis_pyrender import MeshRenderer, look_at  # noqa: E402

MORPH_NAMES = (
    "chest_bust_circumference_cm",
    "waist_circumference_cm",
    "seat_circumference_cm",
    "biceps_circumference_cm",
    "upper_leg_circumference_cm",
)


@dataclass(frozen=True)
class BodyProfile:
    slug: str
    label: str
    stature_cm: float
    morphs_cm: tuple[float, float, float, float, float]


PROFILES = (
    BodyProfile("compact_slim", "Compact slim", 158.0, (-3.0, -5.0, -2.0, -1.0, -1.0)),
    BodyProfile("compact_full", "Compact full", 164.0, (2.0, 4.0, 3.0, 1.0, 2.0)),
    BodyProfile("balanced", "Balanced", 168.0, (0.0, 0.0, 0.0, 0.0, 0.0)),
    BodyProfile("narrow", "Narrow", 174.0, (-4.0, -5.0, -3.0, -1.0, -1.0)),
    BodyProfile("athletic", "Athletic", 178.0, (4.0, -3.0, 0.0, 3.0, 2.0)),
    BodyProfile("defined_waist", "Defined waist", 172.0, (3.0, -5.0, 6.0, 1.0, 3.0)),
    BodyProfile("broad", "Broad", 183.0, (6.0, 1.0, 2.0, 2.0, 2.0)),
    BodyProfile("stocky", "Stocky", 176.0, (5.0, 7.0, 5.0, 2.0, 3.0)),
    BodyProfile("tall_lean", "Tall lean", 190.0, (-2.0, -4.0, -2.0, 0.0, -1.0)),
    BodyProfile("tall_powerful", "Tall powerful", 194.0, (6.0, 3.0, 4.0, 3.0, 4.0)),
)


PALETTE = (
    (91, 155, 213, 255),
    (237, 125, 49, 255),
    (112, 173, 71, 255),
    (165, 104, 180, 255),
    (255, 192, 0, 255),
    (68, 114, 196, 255),
    (192, 80, 77, 255),
    (99, 190, 123, 255),
    (128, 100, 162, 255),
    (61, 165, 178, 255),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("assets"))
    parser.add_argument("--output-dir", type=Path, default=Path("out/tailor_population_10"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--lod", choices=("mid", "low"), default="low")
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--tape-samples", type=int, default=48)
    parser.add_argument("--preview-size", type=int, default=420)
    return parser.parse_args()


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    filenames = ("arialbd.ttf", "segoeuib.ttf") if bold else ("arial.ttf", "segoeui.ttf")
    for filename in filenames:
        try:
            return ImageFont.truetype(filename, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _camera_poses(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    center = (vmin + vmax) * 0.5
    height = float(vmax[1] - vmin[1])
    distance = max(3.8, height * 2.25)
    front = look_at(
        center + np.array([0.0, 0.0, distance], dtype=np.float32),
        center,
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    side = look_at(
        center + np.array([distance, 0.0, 0.0], dtype=np.float32),
        center,
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
    )
    return front, side


def _annotate_view(
    image: np.ndarray,
    *,
    index: int,
    label: str,
    measurements: dict[str, float],
) -> Image.Image:
    frame = Image.fromarray(image).convert("RGB")
    canvas = Image.new("RGB", (frame.width, frame.height + 66), (244, 246, 249))
    canvas.paste(frame, (0, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 9), f"{index:02d}  {label}", fill=(22, 27, 34), font=_font(20, bold=True))
    summary = (
        f"{measurements['stature_cm']:.0f} cm   "
        f"C/W/H {measurements['chest_bust_circumference_cm']:.0f}/"
        f"{measurements['waist_circumference_cm']:.0f}/"
        f"{measurements['seat_circumference_cm']:.0f} cm"
    )
    draw.text((12, frame.height + 47), summary, fill=(64, 72, 84), font=_font(14))
    return canvas


def _save_pair(front: Image.Image, side: Image.Image, path: Path) -> None:
    pair = Image.new("RGB", (front.width * 2, front.height), (244, 246, 249))
    pair.paste(front, (0, 0))
    pair.paste(side.crop((0, 42, side.width, side.height - 24)), (front.width, 42))
    draw = ImageDraw.Draw(pair)
    draw.text((front.width + 12, 9), "Side", fill=(22, 27, 34), font=_font(20, bold=True))
    pair.save(path, optimize=True)


def _contact_sheet(images: list[Image.Image], path: Path) -> None:
    columns = 5
    tile_width = 340
    tile_height = int(images[0].height * tile_width / images[0].width)
    rows = (len(images) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), (232, 235, 240))
    for index, image in enumerate(images):
        tile = image.resize((tile_width, tile_height), Image.Resampling.LANCZOS)
        x = (index % columns) * tile_width
        y = (index // columns) * tile_height
        sheet.paste(tile, (x, y))
    sheet.save(path, optimize=True)


def _mesh_is_valid(vertices: np.ndarray, faces: np.ndarray) -> bool:
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.all(np.isfinite(vertices)):
        return False
    edges_a = vertices[faces[:, 1]] - vertices[faces[:, 0]]
    edges_b = vertices[faces[:, 2]] - vertices[faces[:, 0]]
    double_areas = np.linalg.norm(np.cross(edges_a, edges_b), axis=1)
    height = float(np.ptp(vertices[:, 1]))
    return 1.45 <= height <= 2.05 and float(np.quantile(double_areas, 0.001)) > 1e-8


def _measurement_row(
    model_id: str,
    profile: BodyProfile,
    measurements: dict[str, float],
) -> dict[str, str | float]:
    row: dict[str, str | float] = {
        "model_id": model_id,
        "profile": profile.slug,
        "profile_label": profile.label,
    }
    row.update(measurements)
    return row


def main() -> None:
    args = _parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    layer = SOMALayer(
        data_root=args.data_root,
        lod=args.lod,
        device=device,
        identity_model_type="mhr",
        mode="dense",
        correctives_model_path=None,
    )
    measurer = SOMATailorMeasurer.from_layer(layer, num_tape_samples=args.tape_samples)
    identity_neutral = torch.zeros(1, 45, device=device)
    scales_neutral = torch.zeros(1, 68, device=device)
    layer.prepare_identity(identity_neutral, scales_neutral, repose_to_bind_pose=False)
    public_bind = layer.public_bind_transforms_world(layer._cached_bind_transforms_world)
    reference_joints = public_bind[..., :3, 3]
    morph_basis, diagnostics = build_measurement_gradient_basis(
        measurer,
        layer._cached_rest_shape,
        reference_joints,
        MORPH_NAMES,
        faces=layer.faces,
    )
    morph_basis.save(
        args.output_dir / "semantic_morph_basis.npz",
        metadata={
            "seed": args.seed,
            "lod": args.lod,
            "condition_number": diagnostics.condition_number,
        },
    )

    faces = layer.faces.detach().cpu().numpy()
    renderer = MeshRenderer(
        image_size=args.preview_size,
        bg_color=(0.965, 0.972, 0.982, 1.0),
        focal_length=720.0,
        light_intensity=4.5,
    )
    rows: list[dict[str, str | float]] = []
    manifest_models: list[dict[str, object]] = []
    front_images: list[Image.Image] = []
    side_images: list[Image.Image] = []

    try:
        for index, profile in enumerate(PROFILES, start=1):
            model_id = f"model_{index:02d}_{profile.slug}"
            identity_values = rng.normal(0.0, 0.72, size=45).astype(np.float32)
            identity_values[20:40] *= 0.55
            identity_values[40:] *= 0.35
            identity_values = np.clip(identity_values, -1.35, 1.35)
            scale_values = np.clip(rng.normal(0.0, 0.055, size=68).astype(np.float32), -0.14, 0.14)
            bone_values = np.clip(rng.normal(0.0, 0.14, size=6).astype(np.float32), -0.28, 0.28)
            morph_values = np.asarray(profile.morphs_cm, dtype=np.float32)
            morph_values += rng.normal(0.0, 0.35, size=len(MORPH_NAMES)).astype(np.float32)

            identity = torch.as_tensor(identity_values, device=device).unsqueeze(0)
            scales = torch.as_tensor(scale_values, device=device).unsqueeze(0)
            bone_flexibles = torch.as_tensor(bone_values, device=device).unsqueeze(0)
            coefficients = torch.as_tensor(morph_values, device=device).unsqueeze(0)
            offsets = morph_basis(coefficients)

            with torch.no_grad():
                layer.prepare_identity(
                    identity,
                    scales,
                    repose_to_bind_pose=False,
                    kwargs={"bone_length_flexibles": bone_flexibles},
                    rest_shape_offsets=offsets,
                )
                y_values = layer._cached_rest_shape[0, :, 1]
                current_height_cm = float(((y_values.max() - y_values.min()) * 100.0).cpu())
                global_scale = profile.stature_cm / current_height_cm
                layer.prepare_identity(
                    identity,
                    scales,
                    repose_to_bind_pose=False,
                    global_scale=global_scale,
                    kwargs={"bone_length_flexibles": bone_flexibles},
                    rest_shape_offsets=offsets,
                )
                measured = measurer.measure_prepared_layer(layer)

            vertices = layer._cached_rest_shape[0].detach().cpu().numpy()
            if not _mesh_is_valid(vertices, faces):
                raise RuntimeError(f"Generated invalid body for {model_id}")
            measurements = {
                name: float(measured[name][0].detach().cpu()) for name in MEASUREMENT_NAMES
            }
            row = _measurement_row(model_id, profile, measurements)
            rows.append(row)

            color = PALETTE[index - 1]
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            mesh.visual.vertex_colors = np.tile(
                np.asarray(color, dtype=np.uint8), (len(vertices), 1)
            )
            glb_path = args.output_dir / f"{model_id}.glb"
            mesh.export(glb_path)
            npz_path = args.output_dir / f"{model_id}.npz"
            np.savez_compressed(
                npz_path,
                vertices=vertices,
                faces=faces,
                identity_coeffs=identity_values,
                scale_params=scale_values,
                bone_length_flexibles=bone_values,
                global_scale=np.asarray(global_scale, dtype=np.float32),
                morph_names=np.asarray(MORPH_NAMES),
                morph_coeffs_cm=morph_values,
                measurement_names=np.asarray(MEASUREMENT_NAMES),
                measurements=np.asarray([measurements[name] for name in MEASUREMENT_NAMES]),
            )

            front_pose, side_pose = _camera_poses(vertices)
            render_color = tuple(channel / 255.0 for channel in color)
            front_array = renderer.render(
                vertices,
                faces,
                mesh_color=render_color,
                cam_pose=front_pose,
                light_dir=np.array([-0.4, -0.6, -1.0], dtype=np.float32),
                roughness=0.72,
                base_color_factor=(0.96, 0.96, 0.96, 1.0),
            )
            side_array = renderer.render(
                vertices,
                faces,
                mesh_color=render_color,
                cam_pose=side_pose,
                light_dir=np.array([-1.0, -0.5, -0.25], dtype=np.float32),
                roughness=0.72,
                base_color_factor=(0.96, 0.96, 0.96, 1.0),
            )
            front_image = _annotate_view(
                front_array,
                index=index,
                label=profile.label,
                measurements=measurements,
            )
            side_image = _annotate_view(
                side_array,
                index=index,
                label=profile.label,
                measurements=measurements,
            )
            front_images.append(front_image)
            side_images.append(side_image)
            _save_pair(front_image, side_image, args.output_dir / f"{model_id}.png")

            manifest_models.append(
                {
                    "model_id": model_id,
                    "profile": profile.slug,
                    "profile_label": profile.label,
                    "target_stature_cm": profile.stature_cm,
                    "global_scale": global_scale,
                    "semantic_morph_coefficients_cm": dict(
                        zip(MORPH_NAMES, morph_values.tolist(), strict=True)
                    ),
                    "measurements": measurements,
                    "files": {
                        "glb": glb_path.name,
                        "npz": npz_path.name,
                        "preview": f"{model_id}.png",
                    },
                }
            )
            print(f"generated {model_id}: {measurements['stature_cm']:.1f} cm")
    finally:
        renderer.delete()

    csv_path = args.output_dir / "measurements_66.csv"
    fieldnames = ["model_id", "profile", "profile_label", *MEASUREMENT_NAMES]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    _contact_sheet(front_images, args.output_dir / "contact_sheet_front.png")
    _contact_sheet(side_images, args.output_dir / "contact_sheet_side.png")
    _contact_sheet(
        [
            Image.open(args.output_dir / f"model_{index:02d}_{profile.slug}.png").convert("RGB")
            for index, profile in enumerate(PROFILES, start=1)
        ],
        args.output_dir / "contact_sheet_front_side.png",
    )

    manifest = {
        "generator": "SOMA-X MHR + measurement-driven semantic morph layer",
        "seed": args.seed,
        "device": device,
        "lod": args.lod,
        "count": len(PROFILES),
        "measurement_catalog_size": len(MEASUREMENT_NAMES),
        "morph_basis_condition_number": diagnostics.condition_number,
        "notes": [
            "Static neutral rest-shape meshes; GLB files do not include a skeleton.",
            "Measurements are generated by the current research estimator and are not calibrated scan truth.",
            "Semantic morph coefficients are local first-order controls, followed by mesh re-measurement.",
        ],
        "models": manifest_models,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    readme = "# Tailor population (10 bodies)\n\n"
    readme += "Generated by the local SOMA-X MHR backend plus the measurement-driven semantic morph layer.\n\n"
    readme += "- `*.glb`: static body mesh for visual comparison or DCC import\n"
    readme += "- `*.npz`: vertices, topology, generation parameters, and all 66 measurements\n"
    readme += "- `measurements_66.csv`: one row per body with the full measurement catalog\n"
    readme += "- `manifest.json`: reproducibility metadata and per-body file map\n"
    readme += "- `contact_sheet_*.png`: front and side visual comparisons\n\n"
    readme += "The current measurement estimator is research code and has not yet been calibrated against scan ground truth.\n"
    (args.output_dir / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), "count": len(PROFILES)}))


if __name__ == "__main__":
    main()

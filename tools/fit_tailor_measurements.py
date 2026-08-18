# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit an MHR-backed SOMA body from named tailoring measurements."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soma import (  # noqa: E402
    MEASUREMENT_BY_NAME,
    SOMALayer,
    SOMAMeasurementFitter,
    SOMATailorMeasurer,
    build_measurement_gradient_basis,
)


def _target(value: str) -> tuple[str, float]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("target must use NAME=VALUE syntax")
    name, raw = value.split("=", 1)
    if name not in MEASUREMENT_BY_NAME:
        raise argparse.ArgumentTypeError(f"unknown measurement {name!r}")
    try:
        number = float(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid numeric value {raw!r}") from error
    return name, number


def _morphable(name: str) -> bool:
    definition = MEASUREMENT_BY_NAME[name]
    if definition.domain == "profile":
        return True
    tokens = ("circumference", "_arc_", "bust_front", "across_", "bust_span")
    return definition.domain == "shape" and any(token in name for token in tokens)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit MHR identity, scale, and semantic morphs to tailoring measurements."
    )
    parser.add_argument(
        "--target",
        action="append",
        type=_target,
        required=True,
        metavar="NAME=VALUE",
        help="Measurement target in catalog units; repeat for multiple targets.",
    )
    parser.add_argument("--data-root", type=Path, default=Path("assets"))
    parser.add_argument("--output", type=Path, default=Path("out/tailor_fit.npz"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--lod", default="low", choices=("mid", "low"))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--tape-samples", type=int, default=64)
    parser.add_argument(
        "--no-semantic-morphs",
        action="store_true",
        help="Fit only native MHR identity and scale parameters.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    targets = dict(args.target)
    pose_targets = [
        name for name in targets if MEASUREMENT_BY_NAME[name].domain == "pose"
    ]
    if pose_targets:
        raise SystemExit(
            "This command fits neutral shape only; remove pose targets: " + ", ".join(pose_targets)
        )

    layer = SOMALayer(
        data_root=args.data_root,
        lod=args.lod,
        device=device,
        identity_model_type="mhr",
        mode="dense",
        correctives_model_path=None,
    )
    measurer = SOMATailorMeasurer.from_layer(
        layer,
        num_tape_samples=args.tape_samples,
    )
    identity = torch.zeros(1, 45, device=device)
    scales = torch.zeros(1, 68, device=device)
    layer.prepare_identity(identity, scales, repose_to_bind_pose=False)

    morph_basis = None
    basis_condition = None
    morph_names = tuple(name for name in targets if _morphable(name))
    if morph_names and not args.no_semantic_morphs:
        public_bind = layer.public_bind_transforms_world(layer._cached_bind_transforms_world)
        reference_joints = public_bind[..., :3, 3]
        morph_basis, diagnostics = build_measurement_gradient_basis(
            measurer,
            layer._cached_rest_shape,
            reference_joints,
            morph_names,
            faces=layer.faces,
        )
        basis_condition = diagnostics.condition_number

    fitter = SOMAMeasurementFitter(layer, measurer, morph_basis)
    result = fitter.fit(
        targets,
        initial_identity=identity,
        initial_scale_params=scales,
        steps=args.steps,
        learning_rate=args.learning_rate,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ordered_names = tuple(targets)
    np.savez_compressed(
        args.output,
        vertices=layer._cached_rest_shape.detach().cpu().numpy(),
        faces=layer.faces.detach().cpu().numpy(),
        identity_coeffs=result.identity_coeffs.cpu().numpy(),
        scale_params=(
            np.empty((1, 0), dtype=np.float32)
            if result.scale_params is None
            else result.scale_params.cpu().numpy()
        ),
        global_scale=result.global_scale.cpu().numpy(),
        morph_coeffs=(
            np.empty((1, 0), dtype=np.float32)
            if result.morph_coeffs is None
            else result.morph_coeffs.cpu().numpy()
        ),
        measurement_names=np.asarray(ordered_names),
        targets=np.asarray([targets[name] for name in ordered_names], dtype=np.float32),
        achieved=np.asarray(
            [result.achieved[name].item() for name in ordered_names], dtype=np.float32
        ),
        residuals=np.asarray(
            [result.residuals[name].item() for name in ordered_names], dtype=np.float32
        ),
    )
    report = {
        "output": str(args.output.resolve()),
        "device": device,
        "lod": args.lod,
        "steps": args.steps,
        "semantic_morphs": list(morph_names if morph_basis is not None else ()),
        "morph_basis_condition_number": basis_condition,
        "measurements": {
            name: {
                "target": targets[name],
                "achieved": result.achieved[name].item(),
                "residual": result.residuals[name].item(),
                "unit": MEASUREMENT_BY_NAME[name].unit,
            }
            for name in ordered_names
        },
        "initial_loss": result.loss_history[0],
        "final_loss": result.loss_history[-1],
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

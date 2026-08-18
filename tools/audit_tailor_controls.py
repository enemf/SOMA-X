# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify positive and negative mesh response for every non-pose control."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soma import (  # noqa: E402
    MEASUREMENT_BY_NAME,
    NEUTRAL_CONTROL_NAMES,
    HybridMeasurementController,
    SOMALayer,
    SOMATailorMeasurer,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("assets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--lod", choices=("mid", "low"), default="low")
    parser.add_argument("--tape-samples", type=int, default=24)
    return parser.parse_args()


def _step(name: str) -> float:
    unit = MEASUREMENT_BY_NAME[name].unit
    if unit == "score":
        return 0.05
    if name == "stature_cm":
        return 2.0
    if name == "arm_length_delta_cm":
        return 0.5
    return 1.0


def main() -> None:
    args = _parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    layer = SOMALayer(
        data_root=args.data_root,
        lod=args.lod,
        device=device,
        identity_model_type="mhr",
        mode="dense",
        correctives_model_path=None,
    )
    measurer = SOMATailorMeasurer.from_layer(layer, num_tape_samples=args.tape_samples)
    controller = HybridMeasurementController.load(args.controller, device=device)
    positive = torch.cat(
        [controller.tensor_from_mapping({name: _step(name)}) for name in controller.control_names],
        dim=0,
    )
    negative = torch.cat(
        [controller.tensor_from_mapping({name: -_step(name)}) for name in controller.control_names],
        dim=0,
    )
    requested = torch.cat((positive, negative), dim=0)
    output = controller(requested, enforce_consistency=False)
    with torch.no_grad():
        layer.prepare_identity(
            output.identity_delta,
            output.scale_delta,
            repose_to_bind_pose=False,
            global_scale=output.global_scale,
            kwargs={"bone_length_flexibles": output.bone_length_flexibles_delta},
            rest_shape_offsets=output.rest_shape_offsets,
        )
        measured = measurer.measure_prepared_layer(layer, names=NEUTRAL_CONTROL_NAMES)
    achieved = torch.stack([measured[name] for name in NEUTRAL_CONTROL_NAMES], dim=1)
    reference = controller.reference_values[None, :]
    change = achieved - reference
    count = controller.num_controls
    results = {}
    failed = []
    for index, name in enumerate(controller.control_names):
        step = _step(name)
        plus = float(change[index, index].detach().cpu())
        minus = float(change[count + index, index].detach().cpu())
        threshold = 0.001 if MEASUREMENT_BY_NAME[name].unit == "score" else 0.02
        passed = plus > threshold and minus < -threshold
        if not passed:
            failed.append(name)
        results[name] = {
            "unit": MEASUREMENT_BY_NAME[name].unit,
            "requested_positive": step,
            "achieved_positive_change": plus,
            "positive_gain": plus / step,
            "requested_negative": -step,
            "achieved_negative_change": minus,
            "negative_gain": minus / -step,
            "bidirectional": passed,
        }
    report = {
        "control_count": count,
        "pose_controls_present": sorted(set(controller.control_names) - set(NEUTRAL_CONTROL_NAMES)),
        "bidirectional_control_count": count - len(failed),
        "all_controls_bidirectional": not failed,
        "failed_controls": failed,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    if failed:
        raise RuntimeError(f"Controls without bidirectional response: {failed}")


if __name__ == "__main__":
    main()

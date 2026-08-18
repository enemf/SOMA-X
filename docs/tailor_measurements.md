# Measurement-driven tailoring bodies

SOMA-X can use MHR as a realistic identity prior while fitting a stable contract of
66 tailoring measurements and configuration values. The extension lives in
`soma.measurements` and keeps the original MHR assets unchanged.

## Parameter domains

The 66-value catalog is deliberately split into three domains:

- 53 `shape` values: circumferences, lengths, widths, arcs, and asymmetries;
- 11 `pose` values: natural-stance shoulder, torso, pelvis, head, arm, and leg
  configuration;
- 2 `profile` values: semantic abdomen and seat prominence.

`SOMAMeasurementFitter` currently fits the neutral `shape` and `profile` domains.
It rejects `pose` targets instead of permanently deforming the rest mesh to mimic a
stance. A natural-stance pose fitter can be layered on the same catalog later.

## Pipeline

1. MHR produces a plausible identity rest shape.
2. SOMA transfers it to a shared topology.
3. `SemanticMorphBasis` adds named rest-shape residuals before skeleton fitting and
   skinning.
4. `SOMATailorMeasurer` re-measures the generated geometry.
5. `SOMAMeasurementFitter` optimizes MHR identity, native scale parameters, global
   scale, and optional semantic morph coefficients.
6. The result reports achieved values and residuals for every requested target.

The semantic basis can be generated without a training dataset.
`build_measurement_gradient_basis` differentiates the measurement functions at a
reference body, forms their Jacobian, smooths its vertex directions, and computes a
damped pseudoinverse. Each resulting coefficient is locally calibrated in the unit
of its measurement. The fitter still re-measures the mesh because this calibration
is only a first-order approximation.

## Full neutral-body controller

`HybridMeasurementController` exposes all 53 `shape` values and both `profile`
values while keeping the 11 pose-domain values out of the control vector. It
combines 20 MHR body-identity channels, 68 native scale channels, six bone-length
flexibles, global scale, and locally calibrated surface directions. The controller
can be built once and saved as a data-only NPZ:

```python
from soma import build_hybrid_measurement_controller

controller, diagnostics = build_hybrid_measurement_controller(layer, measurer)
controller.save("out/hybrid_controller.npz")

deltas = controller.tensor_from_mapping(
    {
        "stature_cm": 3.0,
        "chest_bust_circumference_cm": 2.0,
        "waist_circumference_cm": -1.5,
    }
)
body_parameters = controller(deltas)
```

Several named values are exact algebraic aliases or sums: for example, waist
circumference is the sum of its front and back arcs. Mapping-based inputs propagate
those dependencies automatically, and dense inputs are projected to a consistent
combination. Therefore 55 values are addressable, but they are not 55 independent
anatomical degrees of freedom.

The population tool writes one GLB per body, all parameters, the 55 requested
control deltas, the 66 re-measured outputs, distribution statistics, quality checks,
and front/side preview sheets. Bidirectional control can be audited independently:

```bash
python tools/audit_tailor_controls.py \
  --controller out/tailor_dataset_1000/hybrid_controller.npz \
  --output out/tailor_dataset_1000/control_audit.json
```

## Command-line example

```bash
python tools/fit_tailor_measurements.py \
  --data-root assets \
  --target stature_cm=178 \
  --target neck_circumference_cm=40 \
  --target chest_bust_circumference_cm=102 \
  --target waist_circumference_cm=86 \
  --target shoulder_to_wrist_cm=64 \
  --steps 200 \
  --output out/shirt_body.npz
```

The command writes:

- an NPZ containing SOMA vertices, faces, fitted MHR parameters, morph coefficients,
  targets, achieved values, and residuals;
- a JSON report beside the NPZ with human-readable per-measurement errors.

## Python API

```python
import torch
from soma import SOMALayer, SOMAMeasurementFitter, SOMATailorMeasurer

layer = SOMALayer(
    data_root="assets",
    lod="low",
    device="cuda",
    identity_model_type="mhr",
    correctives_model_path=None,
)
measurer = SOMATailorMeasurer.from_layer(layer)
fitter = SOMAMeasurementFitter(layer, measurer)

result = fitter.fit(
    {
        "stature_cm": 178.0,
        "chest_bust_circumference_cm": 102.0,
        "waist_circumference_cm": 86.0,
    }
)

print(result.achieved)
print(result.residuals)
```

For a custom basis, prepare one reference identity, obtain the public bind-joint
positions, and call `build_measurement_gradient_basis`. Pass the returned
`SemanticMorphBasis` to `SOMAMeasurementFitter`.

## Rest-shape extension point

`SOMALayer.prepare_identity` and `SOMALayer.forward` accept
`rest_shape_offsets`. Offsets are applied in the identity model's SOMA topology and
output unit before skeleton fitting, LOD transfer, bind-pose reposing, pose
correctives, and skinning. This ordering keeps semantic deformation attached to the
rig rather than applying a world-space edit after posing.

## Accuracy status

The implementation is an engineering baseline, not an ISO-certified body scanner.
All 66 values are finite and differentiable on the tested MHR low-LOD path, and the
inverse fitter is covered by end-to-end gradient tests. Anatomical plane locations,
soft-tape temperatures, and profile-score normalization still require calibration
against manually landmarked scans before production use.

In particular:

- the mesh-fit residual is separate from photo-to-body estimation error;
- arbitrary combinations of 66 targets may be physiologically inconsistent;
- the fitter always returns achieved values instead of claiming that every target
  was reached exactly;
- garment ease is a pattern parameter and must not be baked into body measurements.

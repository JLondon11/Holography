# Matched numerical propagation optimization: three acquired IXI validation subjects

**Evidence status:** Results transcribed from the user's local terminal output. Original CSV and MRI volumes were not independently accessed by the GitHub integration. The script `experiments/compare_matched_propagator_optimization.py` was run for IXI-002, IXI-337, and IXI-373 using 80 Adam steps at lr=0.05, with one shared frozen PhaseCNN initializer per subject and separately optimized phase masks for each forward operator. The three slice-derived display targets are simulated at 4, 6, and 8 mm. No synthetic MRI, nominal-test access during this run, measured optical holograms, clinical tissue optics, or hardware experiments.

**Checkpoint SHA256:** `cfb80dfbb701b8126657163045755455cf5d64bef676a3d8f22a45b2be601c8c`.

**Manifest SHA256:** `dc68afaf4d40183aff16a50bfe7a41cb06405861a5d5efaa95abf0fcc8037983`.

## Same-operator reconstruction MSE (mean over 3 subjects at each depth)

| Forward operator used in both refinement and evaluation | 4 mm | 6 mm | 8 mm | Depth-averaged |
|---|---:|---:|---:|---:|
| Legacy band-limited | 0.3527316700 | 0.3990590691 | 0.4749307025 | 0.4089071472 |
| 2× padded band-limited | 0.3944951385 | 0.4864863557 | 0.5678843905 | 0.4829552949 |
| 4× padded band-limited | 0.3943474730 | 0.4851863597 | 0.5672504999 | 0.4822614442 |

Relative to the legacy mean MSE, 2× padding raises the depth-averaged MSE approximately 18.11% and 4× raises it approximately 17.94%. Results have three subjects only and are not uncertainty-calibrated.

## Gradient magnitude Pearson correlations (mean over subjects)

| Forward operator | 4 mm | 6 mm | 8 mm | Depth-averaged |
|---|---:|---:|---:|---:|
| Legacy band-limited | 0.8022887763 | 0.7153782125 | 0.6380417629 | 0.7185695839 |
| 2× padded band-limited | 0.7107141653 | 0.6413912936 | 0.5776700393 | 0.6432584994 |
| 4× padded band-limited | 0.7131547735 | 0.6408213033 | 0.5793432433 | 0.6444397734 |

## Optimizer CPU time per subject, excluding CNN inference

| Forward operator | Mean seconds | Relative to legacy |
|---|---:|---:|
| Legacy | 0.4427265093 | 1.00× |
| 2× padded | 0.7780719913 | 1.76× |
| 4× padded | 2.7602058970 | 6.23× |

Runtimes were reported once per subject/method then repeated for the three depth entries; **do not multiply by three or represent nine records as nine independent runtime observations**. This is a small, non-randomized CPU timing pilot.

## Interpretation

The legacy forward operator yields the lowest simulated same-operator MSE and highest gradient magnitude correlation under the existing PhaseCNN-initialized, 80-step setup. This is *not* evidence that the legacy model is more physically accurate than the padded alternatives. It was also the operator used to train the PhaseCNN initialization, and all results measure agreement with prescribed intensity targets under each model's own simulated propagation. The phase-mask optimization and reconstruction error improve substantially over the earlier cross-model sensitivity check, confirming that part of that earlier discrepancy arose from evaluating legacy-optimized masks under a different forward operator.

No claim is made about real-world diffraction efficiency, clinically faithful brain reconstruction, axial crosstalk measured on optical hardware, or validated physical image formation. The initial 93-subject nominal test cohort was previously accessed by original PhaseCNN training, so is not untouched.

## Follow-up research gates

1. Repeat on the full 88 validation subjects with paired per-subject analysis and uncertainty intervals, if scientifically justified.
2. Isolate initialization bias by comparing matched random and PhaseCNN starts under each operator and matching wall-clock compute as well as iterations.
3. Check propagation conventions and boundary effects against a trusted independently implemented numerical reference, avoiding simplistic bandlimit removal.
4. Examine interior and outer-region fidelity plus visual speckle; preserve 20-step frozen benchmarks.
5. Obtain independent acquired MRI cohorts for a defensible independent final evaluation.

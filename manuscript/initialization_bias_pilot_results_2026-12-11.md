# Initialization bias and optimization budget: acquired IXI pilot (2026-12-11)

**Provenance.** Results reproduced verbatim (rounded in tables) from user-provided local `experiments/evaluate_initialization_bias.py` output. The GitHub connector did not independently access the acquired NIfTI scans or per-plane CSV. Real acquired IXI T1 validation subjects: IXI-002, IXI-337, IXI-373, three slice-derived intensity targets each (4/6/8 mm): **3 subjects, 9 target planes**, not 9 independent people. No nominal test split accessed in this run. Frozen PhaseCNN checkpoint SHA256 `cfb80dfbb701b8126657163045755455cf5d64bef676a3d8f22a45b2be601c8c`; manifest SHA256 `dc68afaf4d40183aff16a50bfe7a41cb06405861a5d5efaa95abf0fcc8037983`. Adam lr=0.05, seeded random initial phase 20261211, 80/160 iterations, within-model evaluation.

## Mean MSE, averaged across 3 MRI subjects and 3 target planes

| Initial phase | Operator | 80 iterations | 160 iterations |
|---|---|---:|---:|
| Frozen PhaseCNN | Legacy band-limited | **0.4089071472** | **0.3650626456** |
| Frozen PhaseCNN | 2× padded band-limited | 0.4829552949 | 0.4336952041 |
| Frozen PhaseCNN | 4× padded band-limited | 0.4822614442 | 0.4306275858 |
| Seeded random phase | Legacy band-limited | **0.5877497473** | **0.4792192760** |
| Seeded random phase | 2× padded band-limited | 0.6290820264 | 0.5254894805 |
| Seeded random phase | 4× padded band-limited | 0.6299398405 | 0.5270045381 |

PhaseCNN lowers mean intensity MSE relative to random initialization at 160 steps by 23.82% (legacy), 17.47% (2× padded), and 18.29% (4× padded). The legacy operator also wins from seeded random initialization, so its advantage is **not exclusively** an initialization artifact. This single random seed is not a seed-sensitivity analysis and cannot establish that the model is physically superior.

Under PhaseCNN initialization, doubling 80 to 160 steps reduces mean MSE by 10.72% (legacy), 10.20% (2× padded), and 10.71% (4× padded). Optimization convergence remains unproven.

## Mean gradient-magnitude Pearson correlation

| Initial phase | Operator | 80 iterations | 160 iterations |
|---|---|---:|---:|
| Frozen PhaseCNN | Legacy | 0.718570 | **0.735779** |
| Frozen PhaseCNN | 2× padded | 0.643258 | 0.666616 |
| Frozen PhaseCNN | 4× padded | 0.644440 | 0.668939 |
| Seeded random phase | Legacy | 0.607511 | 0.659038 |
| Seeded random phase | 2× padded | 0.579816 | 0.628099 |
| Seeded random phase | 4× padded | 0.579438 | 0.627580 |

Gradient magnitude similarity is an *image-structure proxy*, not proof of correct anatomy.

## Mean optimizer elapsed CPU seconds per subject (excluding CNN inference)

| Initial phase | Operator | 80 iterations | 160 iterations |
|---|---|---:|---:|
| Frozen PhaseCNN | Legacy | 1.395750 | 2.510197 |
| Frozen PhaseCNN | 2× padded | 2.562616 | 4.939352 |
| Frozen PhaseCNN | 4× padded | 8.474544 | 17.621887 |
| Seeded random phase | Legacy | 1.354368 | 2.616577 |
| Seeded random phase | 2× padded | 2.908656 | 5.796573 |
| Seeded random phase | 4× padded | 9.987708 | 20.235200 |

Each reported subject-method timing was repeated for its three depth records. Timing is **one optimization of all three target planes per subject**, not per-plane cost; do not count planes as independent CPU runs. Pilot timing differs from the earlier smaller timing run and does not constitute controlled performance benchmarking.

## Interpretation and publication restrictions

1. The PhaseCNN starting phase improves all three simulation operators at these budgets. Legacy retains the strongest within-model numerical reconstruction even with random starting phase, but the experiments are not a physical optics accuracy comparison.
2. This is a selected three-subject pilot with one random seed and no formal independent holdout. Avoid claims of statistical significance or full-cohort generalization.
3. The existing results do **not** establish cortical detail, clinical segmentation accuracy, axial holographic isolation measured optically, calibrated speckle, real-time operation, or a physically observed 3D display.
4. All MRI sources are real acquisitions. Simulated propagated optical intensities are not synthetic MRI images; random phases are algorithmic initializations only.
5. The original 93-subject nominal test split was accessed once in the original PhaseCNN training; it must not be characterized as untouched.

## Next experiments

- **Numerical verification gate:** User previously reported failures in discrete ASM reference tests. A complex128 FFT-frequency dtype fix was committed; the user's full post-fix test rerun has not yet been provided. Confirm those tests before high-confidence numerical correctness claims.
- **Anatomical fidelity:** Plot 160-step target and reconstructed intensity images for all three depths with fixed display normalization and quantify interior high-frequency image structures, directional gradients and spatial-frequency error; distinguish speckle from valid edges.
- **Sampling and initialization:** Multiple random seeds and paired 88-subject acquired MRI validation analysis; compare equal iteration and elapsed time; check independent propagation reference approximations rather than judging physical accuracy by self-model MSE.
- **External validation:** A separately acquired MRI cohort for unbiased generalization, and real optical SLM/camera calibration before physical optical claims.

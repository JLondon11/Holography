# Padded angular-spectrum propagation: three-subject cross-model pilot

**Status:** User-supplied local run output, December 2026; results not independently recomputed by this GitHub connector. Acquired IXI T1 validation subjects IXI-002, IXI-337 and IXI-373 only, with three MRI-derived intensity targets at 4, 6, and 8 mm per subject. The same frozen PhaseCNN initialized phase was refined for 80 iterations (Adam, lr=0.05) **using the legacy propagator only**, then evaluated without reoptimization under each propagation model. Manifest SHA-256 `dc68afaf4d40183aff16a50bfe7a41cb06405861a5d5efaa95abf0fcc8037983`; checkpoint SHA-256 `cfb80dfbb701b8126657163045755455cf5d64bef676a3d8f22a45b2be601c8c`.

## Mean squared intensity error

| Forward model | 4 mm | 6 mm | 8 mm |
|---|---:|---:|---:|
| Legacy band-limited (optimized model) | **0.352732** | **0.399059** | **0.474931** |
| 2× centered zero-padded, band-limited | 0.693095 | 0.840430 | 0.801289 |
| 4× centered zero-padded, band-limited | 0.693341 | 0.840961 | 0.800655 |
| 2× centered zero-padded, unfiltered sensitivity | 0.693095 | 0.840430 | 0.803210 |

## Gradient magnitude Pearson correlation

| Forward model | 4 mm | 6 mm | 8 mm |
|---|---:|---:|---:|
| Legacy band-limited | **0.802289** | **0.715378** | **0.638042** |
| 2× band-limited | 0.495782 | 0.405281 | 0.363986 |
| 4× band-limited | 0.495584 | 0.405342 | 0.364954 |
| 2× unfiltered sensitivity | 0.495782 | 0.405281 | 0.360487 |

The model-to-model change is large and the 2× and 4× padded outputs are similar. Removing the transfer cutoff within the padded 2× calculation changes little in this specific experiment; hence **the 17.14% legacy frequency-bin retention at 8 mm is not evidence that bandlimit removal alone can fix reconstruction fidelity**.

**Interpretation:** The phase has been optimized to the legacy forward operator. Changing only the forward operator tests numerical-model sensitivity, **not** comparative optimization quality. A non-periodic, centered zero-padded propagator changes output boundaries and energy in the cropped region; a discrepancy can arise from changed propagation physics approximation, normalization and phase-model mismatch. The pilot does not prove that legacy propagation is more physically accurate or that padding is intrinsically worse.

## Follow-up experiment

Use identical acquired MRI targets, frozen PhaseCNN initialization, learning rate and iteration counts; optimize phases independently under legacy, 2× and 4× padded band-limited operators, and report same-operator MSE, edge correlation, and cross-operator evaluations. Include boundary-sensitive diagnostics; do not replace baseline or claim physical correctness until validated. Matched computational **iteration count does not equal matched runtime** for padded FFT grids; report costs.

## Publication limitations

Real MRI images here prescribe optical *intensity targets*. All propagated fields are simulated, not physically measured holograms, brain tissue optical phase, physical volumetric displays, or clinically validated anatomy. Results are n=3 validation pilot only. The nominal 93-subject test had been accessed in the original PhaseCNN training script; it is not a completely untouched test set.

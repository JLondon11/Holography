# Real acquired IXI T1 validation: convergence and numerical sampling audit

**Status:** user-reported, postprocessed validation output; three subjects only (IXI-002, IXI-337, IXI-373). Recorded December 2026. The local source CSV files and original acquired NIfTI volumes were not directly accessed by this GitHub integration. This is a *simulation* of coherent optical propagation toward MRI-derived target intensity images, not measured optical holograms or physically observed brain tissue.

## Protocol

A frozen PhaseCNN initializes phase-only numerical refinement at 532 nm, sample pitch 3.74 um, 128 by 128 pixels and propagation depths 4, 6 and 8 mm. Compare intensity-only and edge-aware (gradient weight alpha=0.1) optimization for 20, 40 and 80 steps. Mean values below aggregate 3 validation subjects x 3 target planes, and should not be generalized to the 88-subject validation cohort.

## Whole-image intensity MSE, averaged over 3 subjects and 3 depths

| Refinement steps | Intensity-only | Edge-aware |
|---:|---:|---:|
| 20 | 0.663254 | 0.669605 |
| 40 | 0.506983 | 0.513056 |
| 80 | 0.408907 | 0.417041 |

For intensity-only refinement, 20 to 80 steps decreases mean MSE by 38.35%. Edge-aware refinement has slightly higher intensity MSE at each budget, consistent with its distinct optimization objective.

## Intensity-defined interior proxy MSE

| Refinement steps | Intensity-only | Edge-aware |
|---:|---:|---:|
| 20 | 1.319103 | 1.340412 |
| 40 | 1.021795 | 1.049933 |
| 80 | 0.806167 | 0.836233 |

These regions are threshold-derived image proxies, **not** clinical brain segmentation. Residual interior error is high and recognizable fine anatomy remains obscured by artifacts.

## Propagator numerical frequency filtering

| Plane | Fourier frequency bins retained | 80-step intensity-only source-field FFT energy retained |
|---|---:|---:|
| 4 mm | 69.8792% | 93.2200% |
| 6 mm | 30.7678% | 77.6567% |
| 8 mm | 17.1448% | 70.4820% |

The proportions are discrete-frequency and source-spectrum diagnostics, **not** physical diffraction efficiency, physical energy losses, or proof of the cause of reconstruction error. In the existing implementation, a depth-dependent rectangular bandlimit is applied in the Fourier-domain angular-spectrum propagator. Simply disabling it risks aliasing.

## Research interpretation and limitations

- Increasing the number of iterations clearly reduces simulated intensity and interior-proxy MSE on these three subjects but does not demonstrate convergence or high-fidelity anatomical reconstruction.
- The depth-dependent transfer filter retains fewer numerical frequency bins at longer distances; a controlled padding and sampling study is warranted.
- Preserve the original 20-step benchmarks and the frozen CNN checkpoint.
- The 93-subject IXI test split has previously been accessed once during original PhaseCNN training; it is **not** untouched, and should not be advertised as an independent virgin final test set.
- Future methods using padding must compare identical acquired MRI-derived targets, optimization budgets, sampling assumptions and output crops and report both numeric and visual artifacts.
- Nothing here demonstrates experimental optical bench performance, clinical fidelity, tissue-optics reconstruction or physical 3D holographic display.

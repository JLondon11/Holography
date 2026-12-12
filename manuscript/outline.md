# IEEE Transactions on Computational Imaging — evidence-aware research outline

**Working title:** Fourier-Optics-Constrained Phase Refinement for Multi-Plane Computer-Generated Holography Using Acquired MRI-Derived Targets

**Status:** Research manuscript in progress. The repo currently contains an outline and supporting research sections; no verified full IEEE paper. Do not claim novel deep unfolding, clinically faithful volumetric anatomical reconstruction, physical optical experiments or real-time capability.

1. **Introduction:** Phase-only multiplane CGH inverse problem; separate simulated display targets derived from MRI from optical measurement of brain tissue.
2. **Related work:** Band-limited angular spectrum, neural holography and learned 3D holography; assess external methods on comparable protocols before superiority claims.
3. **Optical model:** Scalar diffraction, 128×128 resolution, wavelength 532 nm, pitch 3.74 µm, propagation depths 4/6/8 mm, phase-only uniform amplitude and current periodic-grid FFT transfer filter.
4. **Methods:** Frozen PhaseCNN predictor, Adam physics-based refinement with intensity-only and edge-aware (alpha 0.1) objectives. Explicitly account for target-specific optimization compute.
5. **Acquired dataset:** 581 acquired IXI T1 volumes; 400/88/93 train/validation/nominal test. Slice-derived optical display intensity targets at 0.35/0.50/0.65 fractional positions. No synthetic MRI. The original training run already accessed the nominal 93-subject test once; it is not untouched.
6. **Eighty-eight-subject validation:** PhaseCNN MSE 0.703987 to 20-step hybrid 0.429082; intended target correlation win 264/264 does not equal measured physical axial isolation.
7. **Structural-fidelity tradeoff:** Edge-aware refinement improves gradient magnitude correlation on 264/264 planes but increases mean intensity MSE by 1.23%; inner anatomical detail and speckle artifacts remain problematic.
8. **Three-subject convergence:** IXI-002, IXI-337, IXI-373; intensity-only mean MSE 0.663254 at 20 steps, 0.506983 at 40, 0.408907 at 80. Intensities are synthetic **optical propagation outputs** generated using real MRI targets; they are not synthetic MRI data.
9. **Sampling audit:** Frequency bins retained at 4/6/8 mm 69.8792/30.7678/17.1448 percent. These describe numerical filtering, not physical optical efficiency. Forward-model sensitivity experiment: legacy vs 2x/4x padded band-limited ASM using identical 80-step legacy-optimized phases; unfiltered 2x is an alias-prone control. Pilot completed: evaluation of legacy-optimized phase masks under padded operators increases MSE substantially, but this is **cross-model sensitivity, not a fair separately optimized method comparison**; 2× and 4× padded outputs are nearly identical. See the pilot results record.
10. **Limits:** Threshold-derived region masks are not clinical segmentations. No measured holograms, SLM calibration, optical bench, physical brain tissue optical field, clinically validated display, or 3D axial-resolution demonstration.
11. **Matched propagation pilot (completed, n=3):** Independently optimized 80-step phase masks yield depth-averaged simulated MSE of 0.408907 (legacy), 0.482955 (2× padding), and 0.482261 (4× padding). CPU optimizer times per subject (excluding CNN) are 0.443/0.778/2.760 s. This is within-simulator performance only; the CNN initialization was trained with the legacy operator, and padding does not imply physical validity.
12. **Initialization ablation (completed pilot, n=3):** PhaseCNN starting phase improves simulated reconstruction MSE against one seeded random-phase initialization for legacy, 2× and 4× padded band-limited propagation at 80 and 160 iterations. The legacy operator still produces the lowest simulated MSE with random starting phases: 160-step MSE 0.479219 vs 0.525489 (2×) and 0.527005 (4×). PhaseCNN-initialized legacy reaches MSE 0.365063 at 160 steps. These are model-internal simulation comparisons, not optical physical validation.
13. **Next validation gates:** Confirm passing Mac numerical reference tests after complex128 frequency-grid precision fix; independently audit field/sampling/boundary physics; visually and quantitatively assess 160-step anatomy, run multiple random seeds and paired 88-subject validation, then obtain an independent acquired MRI cohort for final unbiased testing.
14. **Discussion and conclusion:** Bound all claims to simulated multi-plane CGH targeting acquired MRI-derived images.

## Research records

- [Three-subject convergence and numerical sampling audit](validation_convergence_and_sampling_audit.md).
- [Padded angular-spectrum cross-model experiment](../experiments/compare_padded_propagation.py).
- [Padded-propagation pilot findings](padded_propagation_pilot_results_2026-12-11.md).
- [Matched per-propagator optimization experiment](../experiments/compare_matched_propagator_optimization.py).
- [Matched per-propagator optimization pilot results](matched_propagation_optimization_results_2026-12-11.md).
- [Numerical optics verification and initialization protocol](numerical_physics_and_initialization_protocol.md).
- [Discrete propagation unit checks](../tests/test_optical_propagation_reference.py).
- [Initialization-bias ablation implementation](../experiments/evaluate_initialization_bias.py).
- [Three-subject initialization-bias and optimization results](initialization_bias_pilot_results_2026-12-11.md).
- [Complex128 numerical-physics regression record](numerical_asm_precision_regression_2026-12-11.md).
- Prior 88-subject validation results are under `results/`.

**Publication gate:** No high-fidelity volumetric, clinically relevant, optical hardware, real-time or novelty claims without corresponding direct evidence.

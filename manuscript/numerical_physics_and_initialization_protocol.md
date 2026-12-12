# Numerical-physics verification and anatomical-fidelity ablation protocol

**Status: Methods and scripts committed; execution results pending.**

This protocol extends the acquired-IXI-T1 multiplane phase-only CGH simulation. Anatomical MRI volumes are used only as real-acquisition **source images for prescribed optical intensity targets**. No synthetic MRI datasets, physical tissue optical fields or measured holograms are introduced. The original 20-step, 88-subject validation benchmarks and frozen PhaseCNN checkpoint remain unchanged.

## A. Numerical optics checks (before anatomical experiments)

Script: `tests/test_optical_propagation_reference.py`.

- Zero-distance propagation must return the complex input, within floating-point tolerance.
- Compare torch Fourier transfer with a separately implemented NumPy discrete-frequency calculation on even/odd array sizes and ± propagation distances.
- Check the Fourier-mode response of an analytic plane wave and circular-shift equivariance, which is expected for the legacy periodic-grid implementation.
- Confirm the *band-limited* operator's output energy matches the retained input Fourier energy via Parseval's identity. Do **not** assert energy conservation without accounting for filtered frequencies.
- Reject non-complex fields and invalid optical parameters.

These are deterministic **mathematical fixtures**, not simulated MRI subjects. Passing them establishes limited numerical self-consistency, **not** an independently validated physical optical transfer model. A distinct Fresnel/direct Rayleigh–Sommerfeld numerical comparison, aperture and sampling study, and ultimately measured SLM/camera calibration are still needed for claims about physical accuracy.

## B. Initialization bias and optimizer budget

Script: `experiments/evaluate_initialization_bias.py`.

For each acquired IXI validation subject and each of 4, 6 and 8 mm prescribed intensity targets, compare:

| Starting phase | Propagation operator | Iterations |
|---|---|---|
| Frozen PhaseCNN | Legacy, 2× padded, 4× padded | 80, 160 |
| Deterministic random phase (algorithm start only) | Legacy, 2× padded, 4× padded | 80, 160 |

Each run uses Adam lr=0.05, identical optimization objective (mean multiplane intensity squared error), a fixed target and subject-specific RNG seed, and no retraining. Each method is evaluated with the same forward operator used for its own optimization. CPU time per subject excludes CNN inference. The initialization-specific comparison can assess whether legacy-trained PhaseCNN favors the legacy operator; it cannot eliminate potential target/model mismatch or establish optical accuracy.

Record per subject and plane MSE, target intensity Pearson correlation, gradient magnitude Pearson correlation, relative gradient MAE and optimizer wall time. Paired MRI subject comparisons must be primary units of inference; 3 depth planes per subject are not independent human samples. Compare fixed iterations and actual CPU time without assuming 80 iterations has equal cost across Fourier grid sizes.

## C. Interpretation and future validation

Start with the three predeclared validation cases IXI-002, IXI-337, IXI-373, then expand to the complete 88 acquired IXI validation subjects only if calculations and numerical checks pass. Report effect sizes, per-subject paired confidence intervals and visual details, not just mean MSE. Investigate spatial frequency preservation, interior-proxy metrics and speckle patterns separately. No clinical brain segmentation, clinical reconstruction validation, or physical optical demonstration is currently established.

The original 93-subject nominal test split was accessed once by the original training run and must not be represented as a perfectly untouched test set. Independent final performance claims require an independent acquired MRI cohort or a candid limitation statement.

## Execution

```bash
cd ~/Desktop/Holography
conda activate biomedai-medmnist
python tests/test_optical_propagation_reference.py
python experiments/evaluate_initialization_bias.py \
  --manifest '/Volumes/BioMedAI Data Lake/IXI-T1/ixi_t1_manifest.json' \
  --checkpoint results/ixi_t1_phasecnn/best_checkpoint.pt \
  --out results/ixi_t1_phasecnn/initialization_bias_pilot \
  --subjects IXI-002 IXI-337 IXI-373 \
  --steps 80 160 --lr 0.05
```

**Gate:** Do not claim high-fidelity anatomical reproduction or physical optical accuracy without independently verified anatomy preservation, full validation and, for physical claims, optical measurements.

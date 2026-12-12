# Precision discrepancy in numerical ASM reference checks — diagnosis and correction

**Source:** User-provided Mac Terminal output, December 2026, for `python tests/test_optical_propagation_reference.py`: 6 nominal tests, 10 failed subtest/assertions. Zero-distance, invalid-input and periodic-translation checks passed. Eight NumPy-reference subtests on 32×40 and 33×35 arrays, one plane-wave check and one Parseval energy check failed.

## Root cause

The original `src/holography/torch_optics.py` computed `torch.fft.fftfreq` without specifying `dtype`. Consequently, a `complex128` field was propagated using a **float32 Fourier frequency grid**, rather than float64. The angular phase accumulates numerical discrepancies over 4–8 mm and does not agree with NumPy's double-precision FFT-frequency calculation at a 1e-9 tolerance.

## Fix

Commit `5d94c36be9f31ac3ffa8ae64a15dae5832a2f165` sets the FFT-grid real dtype equal to `field.real.dtype`. This changes the double-precision path while preserving the previous single-precision (`complex64`) path used for the frozen IXI validation benchmarks.

In a separately executed local CPU reproduction, the corrected transfer implementation matched a NumPy double-precision calculation to within about `5e-12` in maximum absolute field error over typical tested shapes and distances; Parseval retained-spectrum energy accounting differed by about `1e-14` on the representative 32×40, 8-mm test. **The full repository test suite has not yet been rerun on the user's Mac**; passing the Mac checks is required before declaring regression closure.

## Research implication

This is a precision-handling bug in a complex128 numerical test path, **not** evidence that the original complex64 MRI experiment MSE figures were numerically wrong. Existing complex64 benchmark results remain unchanged by this specific frequency-grid dtype fix. More comprehensive physical validation still requires independent diffraction reference comparisons and hardware calibration.

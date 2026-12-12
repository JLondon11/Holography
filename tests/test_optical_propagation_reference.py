"""Deterministic numerical-optics regression tests (not MRI experiments).

Analytic fields are mathematical fixtures only; no synthetic MRI data.
These checks test discrete implementation consistency, *not* physical
SLM/camera calibration or experimental optical accuracy.
Run: python tests/test_optical_propagation_reference.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from holography.torch_optics import propagate

LAMBDA = 532e-9
PITCH = 3.74e-6


def numpy_reference(field, wavelength, pitch, depth, bandlimit=True):
    """Independent NumPy discrete transfer-function implementation."""
    h, w = field.shape
    fx = np.fft.fftfreq(w, d=pitch)[None, :]
    fy = np.fft.fftfreq(h, d=pitch)[:, None]
    inv_squared = (1 / wavelength) ** 2 - fx * fx - fy * fy
    transfer = np.exp(1j * (2 * np.pi * depth) *
                      np.sqrt(np.maximum(inv_squared, 0)))
    transfer *= inv_squared >= 0
    if depth and bandlimit:
        lx = 1 / (wavelength * np.sqrt(1 + (2 * abs(depth) / (w * pitch)) ** 2))
        ly = 1 / (wavelength * np.sqrt(1 + (2 * abs(depth) / (h * pitch)) ** 2))
        transfer *= ((np.abs(fx) <= lx) & (np.abs(fy) <= ly))
    return np.fft.ifft2(np.fft.fft2(field) * transfer)


class DiscreteASMChecks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261211)
        self.signal = (self.rng.normal(size=(32, 40)) +
                       1j * self.rng.normal(size=(32, 40))).astype(np.complex128)

    def torch_field(self, x=None):
        return torch.from_numpy(self.signal if x is None else x)

    def test_zero_distance_identity(self):
        actual = propagate(self.torch_field(), LAMBDA, PITCH, 0).numpy()
        np.testing.assert_allclose(actual, self.signal, atol=1e-11, rtol=1e-11)

    def test_numpy_discrete_reference(self):
        # Compare transfer operator on several odd/even shapes and distances.
        for shape in ((32, 40), (33, 35)):
            data = (self.rng.normal(size=shape) +
                    1j * self.rng.normal(size=shape)).astype(np.complex128)
            for z in (0.004, 0.006, 0.008, -0.004):
                with self.subTest(shape=shape, depth=z):
                    expect = numpy_reference(data, LAMBDA, PITCH, z)
                    got = propagate(self.torch_field(data), LAMBDA, PITCH, z).numpy()
                    np.testing.assert_allclose(got, expect, atol=1e-9, rtol=1e-9)

    def test_plane_wave_eigenfunction(self):
        h, w, kx, ky, z = 32, 40, 2, 1, 0.004
        yy, xx = np.indices((h, w))
        wave = np.exp(2j * np.pi * (kx * xx / w + ky * yy / h))
        expected = numpy_reference(wave, LAMBDA, PITCH, z)
        got = propagate(self.torch_field(wave), LAMBDA, PITCH, z).numpy()
        np.testing.assert_allclose(got, expected, atol=1e-9, rtol=1e-9)

    def test_periodic_translation_equivariance(self):
        field = self.torch_field()
        shifted = torch.roll(field, shifts=(3, -5), dims=(-2, -1))
        left = propagate(shifted, LAMBDA, PITCH, 0.006)
        right = torch.roll(propagate(field, LAMBDA, PITCH, 0.006),
                           shifts=(3, -5), dims=(-2, -1))
        torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-10)

    def test_energy_accounting_matches_transfer_mask(self):
        # Bandlimited propagation is not generally unitary. Compare output
        # Fourier energy against the exact accepted-input spectrum.
        h, w = self.signal.shape
        z = 0.008
        fy = np.fft.fftfreq(h, d=PITCH)[:, None]
        fx = np.fft.fftfreq(w, d=PITCH)[None, :]
        lx = 1 / (LAMBDA * np.sqrt(1 + (2 * abs(z) / (w * PITCH)) ** 2))
        ly = 1 / (LAMBDA * np.sqrt(1 + (2 * abs(z) / (h * PITCH)) ** 2))
        accepted = ((abs(fx) <= lx) & (abs(fy) <= ly))
        original_spectrum = np.fft.fft2(self.signal)
        predicted_energy = (np.abs(original_spectrum[accepted]) ** 2).sum() / (h * w)
        actual = propagate(self.torch_field(), LAMBDA, PITCH, z).numpy()
        self.assertAlmostEqual(float((np.abs(actual) ** 2).sum()),
                               float(predicted_energy), places=8)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            propagate(torch.ones(16, 16), LAMBDA, PITCH, 0.004)
        with self.assertRaises(ValueError):
            propagate(self.torch_field(), 0, PITCH, 0.004)


if __name__ == "__main__":
    unittest.main(verbosity=2)

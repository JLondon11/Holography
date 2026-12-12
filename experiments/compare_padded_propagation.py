"""Validation-only ASM padding sensitivity for acquired IXI MRI-derived targets.

Compares the same phase mask refined with the legacy forward model under
periodic-grid ASM and 2x/4x centered zero-padded ASM. This is NOT an
optimization comparison, physical display, measured optical field or brain
tissue optical reconstruction. No synthetic MRI or nominal test use.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mri_pipeline import load_volume, build_target_planes
from subject_manifest import read_manifest
from train_mri_subjects import make_model, DEPTHS, WAVELENGTH_M, PITCH_M
from compare_mri_baselines import target_scaled, propagate_planes
from inspect_phase_and_depth import refine
from evaluate_edge_fidelity import structural_metrics


def padded_asm(field, wavelength_m, pitch_m, z_m, factor=2, bandlimit=True):
    """Pad input complex field, propagate on larger grid, and center crop."""
    if not field.is_complex() or field.ndim < 2 or not isinstance(factor, int) or factor < 1:
        raise ValueError("Expected complex field and integer pad factor >= 1")
    h, w = field.shape[-2:]
    dh, dw = h * (factor - 1), w * (factor - 1)
    top, left = dh // 2, dw // 2
    field = F.pad(field, (left, dw - left, top, dh - top))
    hh, ww = field.shape[-2:]
    fy = torch.fft.fftfreq(hh, d=pitch_m, device=field.device).reshape(hh, 1)
    fx = torch.fft.fftfreq(ww, d=pitch_m, device=field.device).reshape(1, ww)
    q = wavelength_m ** -2 - fx.square() - fy.square()
    transfer = torch.exp(1j * z_m * 2 * torch.pi * torch.sqrt(q.clamp_min(0))) * (q >= 0)
    if bandlimit and z_m != 0:
        limx = 1 / (wavelength_m * (1 + (2 * abs(z_m) / (ww * pitch_m)) ** 2) ** .5)
        limy = 1 / (wavelength_m * (1 + (2 * abs(z_m) / (hh * pitch_m)) ** 2) ** .5)
        transfer = transfer * (fx.abs() <= limx) * (fy.abs() <= limy)
    out = torch.fft.ifft2(torch.fft.fft2(field) * transfer)
    return out[..., top:top + h, left:left + w]


def plane_intensities(phase, factor, bandlimit):
    field = torch.polar(torch.ones_like(phase), phase).to(torch.complex64)
    return torch.stack([
        padded_asm(field, WAVELENGTH_M, PITCH_M, z, factor, bandlimit).abs().square()
        for z in DEPTHS
    ])


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(manifest, checkpoint, out, subjects, steps, lr):
    if not subjects or len(set(subjects)) != len(subjects) or steps < 1 or lr <= 0:
        raise ValueError("Provide unique validation subjects and positive steps/lr")
    validation = {r["subject_id"]: r for r in read_manifest(manifest) if r["split"] == "validation"}
    if any(s not in validation for s in subjects):
        raise ValueError("Only validation subject IDs allowed")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["model_name"] != "phase_cnn" or tuple(saved["depths_m"]) != tuple(DEPTHS):
        raise ValueError("Checkpoint model or depths differ from frozen reference")
    for key, expected in (("wavelength_m", WAVELENGTH_M), ("pixel_pitch_m", PITCH_M)):
        if not np.isclose(float(saved[key]), expected, rtol=1e-8, atol=0):
            raise ValueError("Checkpoint optical parameter mismatch: " + key)
    model = make_model("phase_cnn").cpu().eval()
    model.load_state_dict(saved["model"], strict=True)
    methods = (("legacy_bandlimited", 1, True),
               ("padded2_bandlimited", 2, True),
               ("padded4_bandlimited", 4, True),
               ("padded2_unfiltered_sensitivity", 2, False))
    rows = []
    for subject in subjects:
        volume, _ = load_volume(validation[subject]["path"])
        raw, _ = build_target_planes(volume, axis=2, size=int(saved["size"]))
        target = target_scaled(raw)
        with torch.no_grad():
            phase = model(torch.from_numpy(raw)[None])[0].detach()
        # All methods evaluated on the SAME phase optimized with LEGACY model.
        phase = refine(phase, target, steps, lr)
        with torch.no_grad():
            baseline = propagate_planes(phase).cpu().numpy()
            for method, pad, bl in methods:
                predicted = baseline if method == "legacy_bandlimited" else plane_intensities(phase, pad, bl).cpu().numpy()
                for i, depth in enumerate(DEPTHS):
                    truth = target[i].cpu().numpy()
                    stats = structural_metrics(predicted[i], truth)
                    legacy_mse = structural_metrics(baseline[i], truth)["mse"]
                    rows.append(dict(subject_id=subject, method=method, depth_mm=float(depth * 1000),
                                     relative_mse_change=stats["mse"] / max(legacy_mse, 1e-12) - 1, **stats))
        print(f"{subject}: propagation sensitivity saved", flush=True)
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "per_plane.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    means = []
    for method, _, _ in methods:
        for depth in DEPTHS:
            group = [r for r in rows if r["method"] == method and np.isclose(r["depth_mm"], depth * 1000)]
            means.append(dict(method=method, depth_mm=depth * 1000,
                              mean_mse=float(np.mean([r["mse"] for r in group])),
                              mean_gradient_magnitude_pearson=float(np.nanmean([r["gradient_magnitude_pearson"] for r in group])),
                              mean_relative_mse_change=float(np.mean([r["relative_mse_change"] for r in group]))))
    report = dict(subjects=subjects, n_subjects=len(subjects),
                  depth_mm=[z * 1000 for z in DEPTHS], steps=steps, lr=lr,
                  checkpoint_sha256=digest(checkpoint), manifest_sha256=digest(manifest),
                  nominal_test_used_in_this_run=False, methods=means,
                  limitations=[
                      "Real acquired IXI MRIs specify simulated optical display intensity targets, not measured tissue optics.",
                      "Phase masks optimized only under legacy propagation; the padded forward passes are model-sensitivity checks, not reoptimized competing methods.",
                      "Zero-padding changes boundary assumptions and may change alias behavior.",
                      "Unfiltered sensitivity method is not automatically physically or numerically valid.",
                      "No optical bench experiment or clinically validated anatomical reconstruction.",
                      "Nominal test cohort was accessed by original PhaseCNN training and is not untouched."])
    (dest / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--subjects", nargs="+", default=["IXI-002", "IXI-337", "IXI-373"])
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--lr", type=float, default=0.05)
    args = parser.parse_args()
    run(args.manifest, args.checkpoint, args.out, args.subjects, args.steps, args.lr)

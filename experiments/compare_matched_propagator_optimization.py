"""Fair within-model optimization comparison for real acquired IXI validation targets.

For each propagator, start from the SAME frozen PhaseCNN phase, optimize its
own phase with Adam for the SAME number of steps, and report same-operator
metrics. All fields are simulated; not physical optical measurements.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from mri_pipeline import load_volume, build_target_planes
from subject_manifest import read_manifest
from train_mri_subjects import make_model, DEPTHS, WAVELENGTH_M, PITCH_M
from compare_mri_baselines import propagate_planes, target_scaled
from compare_padded_propagation import plane_intensities, digest
from evaluate_edge_fidelity import structural_metrics


METHODS = (
    ("legacy_bandlimited", 1),
    ("padded2_bandlimited", 2),
    ("padded4_bandlimited", 4),
)


def forward(phase, factor):
    return propagate_planes(phase) if factor == 1 else plane_intensities(phase, factor, True)


def optimize(initial, target, factor, steps, lr):
    phase = torch.nn.Parameter(initial.detach().clone())
    opt = torch.optim.Adam([phase], lr=lr)
    start = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = (forward(phase, factor) - target).square().mean()
        loss.backward()
        opt.step()
    seconds = time.perf_counter() - start
    return phase.detach(), seconds


def main(args):
    if args.steps < 1 or args.lr <= 0 or len(set(args.subjects)) != len(args.subjects):
        raise ValueError("Require positive steps/lr and unique subjects")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    valid = {r["subject_id"]: r for r in read_manifest(args.manifest) if r["split"] == "validation"}
    if any(sub not in valid for sub in args.subjects):
        raise ValueError("Every subject must be in validation split (never nominal test)")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt["model_name"] != "phase_cnn" or tuple(float(z) for z in ckpt["depths_m"]) != tuple(DEPTHS):
        raise ValueError("Frozen checkpoint architecture/depth mismatch")
    for key, value in (("wavelength_m", WAVELENGTH_M), ("pixel_pitch_m", PITCH_M)):
        if not np.isclose(float(ckpt[key]), value, rtol=1e-8, atol=0):
            raise ValueError("Frozen checkpoint sampling mismatch")
    model = make_model("phase_cnn").cpu().eval()
    model.load_state_dict(ckpt["model"], strict=True)
    rows = []
    for subject in args.subjects:
        volume, _ = load_volume(valid[subject]["path"])
        raw, _ = build_target_planes(volume, axis=2, size=int(ckpt["size"]))
        target = target_scaled(raw)
        with torch.no_grad():
            initial = model(torch.from_numpy(raw)[None])[0].detach()
        for name, factor in METHODS:
            phase, seconds = optimize(initial, target, factor, args.steps, args.lr)
            with torch.no_grad():
                same = forward(phase, factor).cpu().numpy()
                # Cross-operator discrepancy is diagnostic, not method ranking.
                cross = forward(phase, 1 if factor != 1 else 2).cpu().numpy()
            truth = target.cpu().numpy()
            for index, depth in enumerate(DEPTHS):
                metrics = structural_metrics(same[index], truth[index])
                cross_mse = float(np.mean((cross[index] - truth[index]) ** 2))
                rows.append({
                    "subject_id": subject, "method": name,
                    "depth_mm": float(depth * 1000),
                    "same_operator_mse": metrics["mse"],
                    "same_operator_gradient_magnitude_pearson":
                        metrics["gradient_magnitude_pearson"],
                    "cross_operator_mse_diagnostic": cross_mse,
                    "optimizer_cpu_seconds_excluding_cnn_per_subject": seconds,
                })
            print(f"{subject}: {name} matched-optimization complete", flush=True)
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "per_plane.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for name, _ in METHODS:
        for depth in DEPTHS:
            group = [r for r in rows if r["method"] == name and
                     np.isclose(r["depth_mm"], depth * 1000)]
            summary.append({
                "method": name,
                "depth_mm": float(depth * 1000),
                "n_subjects": len(group),
                "mean_same_operator_mse": float(np.mean([r["same_operator_mse"] for r in group])),
                "mean_same_operator_gradient_magnitude_pearson": float(np.nanmean([
                    r["same_operator_gradient_magnitude_pearson"] for r in group])),
                "mean_optimizer_seconds_per_subject": float(np.mean([
                    r["optimizer_cpu_seconds_excluding_cnn_per_subject"] for r in group]))
            })
    output = {
        "subjects": args.subjects, "n_subjects": len(args.subjects),
        "steps": args.steps, "lr": args.lr,
        "checkpoint_sha256": digest(args.checkpoint),
        "manifest_sha256": digest(args.manifest),
        "methods": summary,
        "nominal_test_used_in_this_run": False,
        "caveats": [
            "Acquired IXI MRI-derived optical display intensity targets only; no synthetic MRI.",
            "All optical propagation and phase optimization are numerical simulations.",
            "Same-iteration comparisons incur different runtimes and Fourier grid sizes.",
            "The frozen PhaseCNN was trained under legacy propagation, so padded optimization inherits initialization bias.",
            "This is a validation subset, not independent testing or optical laboratory validation.",
        ],
    }
    (dest / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--subjects", nargs="+", default=["IXI-002", "IXI-337", "IXI-373"])
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--lr", type=float, default=0.05)
    main(p.parse_args())

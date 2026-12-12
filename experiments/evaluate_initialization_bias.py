"""Acquired-IXI-only initialization bias and phase optimization experiment.

Runs the frozen PhaseCNN and a deterministic random phase start per subject
through legacy/2x/4x bandlimited numerical ASM, 80 and 160 steps.
Only validation subjects may be loaded. Analytic random phases are optimizer
initializations, NOT synthetic MRI or simulated anatomical datasets.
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
from compare_mri_baselines import target_scaled, initialize_phase
from compare_matched_propagator_optimization import METHODS, forward
from compare_padded_propagation import digest
from evaluate_edge_fidelity import structural_metrics


def optimize_checkpoints(initial, target, factor, checkpoints, lr):
    """One Adam trajectory, measured at predeclared step budgets."""
    parameter = torch.nn.Parameter(initial.clone().detach())
    optimizer = torch.optim.Adam([parameter], lr=lr)
    completed = {}
    tic = time.perf_counter()
    for iteration in range(1, max(checkpoints) + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = (forward(parameter, factor) - target).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite optical intensity objective")
        loss.backward()
        optimizer.step()
        if iteration in checkpoints:
            completed[iteration] = (parameter.detach().clone(),
                                    time.perf_counter() - tic)
    return completed


def main(args):
    if not args.subjects or len(set(args.subjects)) != len(args.subjects):
        raise ValueError("Supply unique validation subjects")
    if not args.steps or any(s < 1 for s in args.steps) or len(set(args.steps)) != len(args.steps):
        raise ValueError("Supply distinct positive step budgets")
    if args.lr <= 0:
        raise ValueError("Learning rate must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    valid = {r["subject_id"]: r for r in read_manifest(args.manifest)
             if r["split"] == "validation"}
    if any(s not in valid for s in args.subjects):
        raise ValueError("Every selected subject must be validation-only")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ckpt["model_name"] != "phase_cnn" or tuple(float(z) for z in ckpt["depths_m"]) != tuple(DEPTHS):
        raise ValueError("Frozen checkpoint model/depth mismatch")
    for key, nominal in (("wavelength_m", WAVELENGTH_M), ("pixel_pitch_m", PITCH_M)):
        if not np.isclose(float(ckpt[key]), nominal, atol=0, rtol=1e-8):
            raise ValueError("Frozen checkpoint optical parameters differ")
    model = make_model("phase_cnn").cpu().eval()
    model.load_state_dict(ckpt["model"], strict=True)
    rows = []
    for subject_index, subject in enumerate(args.subjects):
        volume, _ = load_volume(valid[subject]["path"])
        raw, _ = build_target_planes(volume, axis=2, size=int(ckpt["size"]))
        target = target_scaled(raw)
        with torch.no_grad():
            cnn_initial = model(torch.from_numpy(raw)[None])[0].detach()
        random_initial = initialize_phase(int(ckpt["size"]), int(ckpt["size"]),
                                          args.seed + subject_index)
        for start_name, initial in (("phasecnn", cnn_initial), ("random_phase", random_initial)):
            for method, factor in METHODS:
                checkpoints = optimize_checkpoints(initial, target, factor,
                                                   sorted(args.steps), args.lr)
                for steps in sorted(args.steps):
                    final_phase, seconds = checkpoints[steps]
                    with torch.no_grad():
                        simulated = forward(final_phase, factor).numpy()
                    reference = target.numpy()
                    for i, depth in enumerate(DEPTHS):
                        result = structural_metrics(simulated[i], reference[i])
                        rows.append({
                            "subject_id": subject,
                            "initialization": start_name,
                            "method": method,
                            "steps": steps,
                            "depth_mm": float(depth * 1000),
                            "mse": result["mse"],
                            "pixel_pearson": result["pixel_pearson"],
                            "gradient_magnitude_pearson": result["gradient_magnitude_pearson"],
                            "relative_gradient_mae": result["relative_gradient_mae"],
                            "optimization_seconds_per_subject_excluding_cnn": seconds,
                        })
                print(f"{subject}: {start_name} / {method} completed", flush=True)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_subject_plane.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    grouped = []
    for start in ("phasecnn", "random_phase"):
        for method, _ in METHODS:
            for steps in sorted(args.steps):
                group = [r for r in rows if r["initialization"] == start
                         and r["method"] == method and r["steps"] == steps]
                # Means across subjects and depths; do not mistake 3 planes
                # per subject for 3 independent human samples.
                subject_seconds = {
                    r["subject_id"]: r["optimization_seconds_per_subject_excluding_cnn"]
                    for r in group
                }
                grouped.append({
                    "initialization": start, "method": method,
                    "steps": steps, "n_subjects": len(subject_seconds),
                    "n_planes": len(group),
                    "mean_mse": float(np.mean([r["mse"] for r in group])),
                    "mean_gradient_magnitude_pearson": float(np.nanmean(
                        [r["gradient_magnitude_pearson"] for r in group])),
                    "mean_optimization_seconds_excluding_cnn": float(np.mean(
                        list(subject_seconds.values()))),
                })

    report = {
        "subjects": args.subjects,
        "n_subjects": len(args.subjects),
        "steps": sorted(args.steps),
        "lr": args.lr, "seed": args.seed,
        "manifest_sha256": digest(args.manifest),
        "checkpoint_sha256": digest(args.checkpoint),
        "nominal_test_accessed_by_this_script": False,
        "groups": grouped,
        "limitations": [
            "All images are real acquired IXI MRI-derived optical intensity targets.",
            "Computed intensities are simulated optical fields, not synthetic MRIs.",
            "Random phase is only an optimizer initialization, not synthetic MRI data.",
            "Equal iterations are not equal computational time; measured times exclude CNN inference.",
            "The PhaseCNN was trained against legacy propagation, so initialization bias remains informative.",
            "No physical camera or SLM calibration and no claim of clinically faithful anatomy.",
            "The original training program previously accessed the nominal IXI test cohort.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--subjects", nargs="+", default=["IXI-002", "IXI-337", "IXI-373"])
    parser.add_argument("--steps", nargs="+", type=int, default=[80, 160])
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261211)
    main(parser.parse_args())

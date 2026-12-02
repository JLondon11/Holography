"""Real IXI MRI validation: matched visual CGH reconstruction and edge diagnostics.

No synthetic MRI, no optical bench claims, no test-subject access.
Run from the holography repo root after putting this file in experiments/.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from mri_pipeline import load_volume, build_target_planes
from subject_manifest import read_manifest
from train_mri_subjects import make_model, DEPTHS, WAVELENGTH_M, PITCH_M
from compare_mri_baselines import target_scaled
from compare_edge_aware_refinement import optimize
from evaluate_edge_fidelity import gradient_magnitude, structural_metrics


def orientation_cosine(pred, target, threshold=0.25):
    """Mean gradient-vector cosine on reference edges, suppressing flat regions."""
    py, px = np.gradient(np.asarray(pred, dtype=np.float64))
    ty, tx = np.gradient(np.asarray(target, dtype=np.float64))
    gm = np.hypot(tx, ty)
    selected = gm > threshold * np.max(gm)
    if not np.any(selected):
        return float('nan')
    denom = np.hypot(px, py) * gm
    valid = selected & (denom > 1e-12)
    if not valid.any():
        return float('nan')
    cosine = (px * tx + py * ty) / np.maximum(denom, 1e-12)
    return float(np.mean(cosine[valid]))


def run(manifest, checkpoint, out, subjects, alpha=0.1, steps=20, lr=0.05, axis=2):
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError('Specify unique validation MRI subjects')
    if steps < 1 or lr <= 0 or alpha <= 0 or axis not in (0, 1, 2):
        raise ValueError('Invalid optimization parameters')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    records = {r['subject_id']: r for r in read_manifest(manifest)
               if r['split'] == 'validation'}
    if any(s not in records for s in subjects):
        raise ValueError('Requested subject is not in the validation split')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['model_name'] != 'phase_cnn':
        raise ValueError('Expected frozen PhaseCNN checkpoint')
    if tuple(float(z) for z in saved['depths_m']) != tuple(DEPTHS):
        raise ValueError('Checkpoint depths disagree with optical model')
    for key, expected in (('wavelength_m', WAVELENGTH_M),
                          ('pixel_pitch_m', PITCH_M)):
        if not np.isclose(float(saved[key]), expected, rtol=1e-8, atol=0):
            raise ValueError('Checkpoint mismatch: ' + key)
    model = make_model('phase_cnn').cpu().eval()
    model.load_state_dict(saved['model'], strict=True)
    size = int(saved['size'])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    measures = []

    for subject in subjects:
        volume, _ = load_volume(records[subject]['path'])
        planes, indices = build_target_planes(volume, axis=axis, size=size)
        target = target_scaled(planes)
        with torch.no_grad():
            phase = model(torch.from_numpy(planes)[None])[0].detach()
        baseline, _ = optimize(phase, target, steps, lr, 0.0)
        candidate, _ = optimize(phase, target, steps, lr, alpha)
        desired = target.numpy()
        # One contrast mapping for ALL methods for a given optical depth.
        fig, axes = plt.subplots(6, 3, figsize=(12, 18), layout='constrained')
        for k, z in enumerate(DEPTHS):
            images = (desired[k], baseline[k], candidate[k])
            intensity_vmax = max(float(np.percentile(item, 99.5)) for item in images)
            intensity_vmax = max(intensity_vmax, 1e-8)
            gradients = tuple(gradient_magnitude(item) for item in images)
            gradient_vmax = max(float(np.percentile(item, 99.5)) for item in gradients)
            gradient_vmax = max(gradient_vmax, 1e-8)
            for j, (image, grad) in enumerate(zip(images, gradients)):
                axis_intensity = axes[j, k]
                axis_intensity.imshow(image, cmap='gray', vmin=0, vmax=intensity_vmax)
                heading = ('Target intensity', 'Original hybrid', 'Edge-aware hybrid')[j]
                axis_intensity.set_title(f'{heading} | {z*1000:g} mm')
                ax_grad = axes[j+3, k]
                ax_grad.imshow(grad, cmap='magma', vmin=0, vmax=gradient_vmax)
                ax_grad.set_title(f'{heading} | gradient magnitude')
                for ax in (axis_intensity, ax_grad):
                    ax.set_xticks([])
                    ax.set_yticks([])
            for name, image in (('intensity_only', baseline[k]),
                                ('edge_aware', candidate[k])):
                metrics = structural_metrics(image, desired[k])
                measures.append({
                    'subject_id': subject, 'depth_mm': float(z*1000),
                    'slice_index': int(indices[k]), 'method': name,
                    'edge_direction_cosine': orientation_cosine(image, desired[k]),
                    **metrics,
                })
        fig.suptitle(subject + ': real acquired MRI targets; simulated optical intensity and gradient maps',
                     fontsize=13)
        fig.savefig(out / f'{subject}_matched_comparison.png', dpi=180)
        plt.close(fig)
        print(f'{subject}: matched comparison saved', flush=True)

    with (out / 'image_structure_comparison.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(measures[0]))
        writer.writeheader()
        writer.writerows(measures)
    (out / 'run_info.json').write_text(json.dumps({
        'subjects': subjects,
        'steps': steps,
        'edge_weight': alpha,
        'lr': lr,
        'test_subjects_accessed_by_this_script': False,
        'interpretation': 'Visual comparison and image-gradient orientation are descriptive validation diagnostics, not optical measurements or proof of clinical anatomical preservation.',
        'common_intensity_and_gradient_scales': 'shared within depth across methods, computed independently by image type',
    }, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--subjects', nargs='+', default=['IXI-002', 'IXI-337', 'IXI-373'])
    p.add_argument('--alpha', type=float, default=0.1)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--axis', type=int, default=2)
    args = p.parse_args()
    run(args.manifest, args.checkpoint, args.out, args.subjects,
        args.alpha, args.steps, args.lr, args.axis)

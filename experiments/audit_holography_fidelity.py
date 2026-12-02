"""Validation-only optical sampling, anatomy-region, and convergence audit.

Real acquired IXI T1 MRI volumes provide prescribed display target intensities.
The optical fields are NUMERICALLY simulated; they are not observed tissue fields.
No synthetic MRI generation, no neural retraining, no held-out-test evaluation.

Place in experiments/ in the existing Holography research repository.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import binary_erosion

from mri_pipeline import load_volume, build_target_planes
from subject_manifest import read_manifest
from train_mri_subjects import make_model, DEPTHS, WAVELENGTH_M, PITCH_M
from compare_mri_baselines import propagate_planes, target_scaled
from compare_edge_aware_refinement import gradient_magnitude_torch


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def optimize_trace(start_phase, target, steps, lr, alpha, checkpoints):
    phase = torch.nn.Parameter(start_phase.clone().detach())
    optimizer = torch.optim.Adam([phase], lr=lr)
    target_edge = gradient_magnitude_torch(target).detach()
    norm = target_edge.mean().clamp_min(1e-6)
    output = {}
    begin = time.perf_counter()
    for it in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = propagate_planes(phase)
        mse = (prediction - target).square().mean()
        if alpha:
            gradient_mae = (gradient_magnitude_torch(prediction) - target_edge).abs().mean()
            loss = mse + alpha * gradient_mae / norm
        else:
            loss = mse
        if not torch.isfinite(loss).item():
            raise RuntimeError('Nonfinite optimization objective at iteration ' + str(it))
        loss.backward()
        optimizer.step()
        if it in checkpoints:
            with torch.no_grad():
                intensity = propagate_planes(phase).detach().cpu().numpy()
                phase_np = phase.detach().cpu().numpy().copy()
            output[it] = (intensity, phase_np, time.perf_counter() - begin)
    return output


def region_masks(target, threshold=0.20, erode=4):
    """Image-intensity-defined regions (not segmentation of tissue)."""
    foreground = np.asarray(target) > threshold
    interior = binary_erosion(foreground, iterations=erode)
    rim = foreground & ~interior
    background = ~foreground
    return {'interior_proxy': interior, 'rim_proxy': rim,
            'background_proxy': background}


def grad_stats(pred, target, mask):
    yp, xp = np.gradient(np.asarray(pred, dtype=np.float64))
    yt, xt = np.gradient(np.asarray(target, dtype=np.float64))
    gp, gt = np.hypot(xp, yp), np.hypot(xt, yt)
    n = int(np.count_nonzero(mask))
    if n < 8:
        return None, None, None
    err = float(np.mean((pred[mask] - target[mask])**2))
    a, b = gp[mask], gt[mask]
    corr = (float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-10 and b.std() > 1e-10
            else None)
    denom = gp * gt
    # Align gradient directions only where target and prediction carry an edge.
    valid = mask & (gt > max(1e-10, 0.25 * float(gt.max()))) & (gp > 1e-8)
    cosine = (float(np.mean(((xp * xt + yp * yt) / np.maximum(denom, 1e-12))[valid]))
              if np.count_nonzero(valid) >= 8 else None)
    return err, corr, cosine


def bandlimit_energy_fraction(phase, depths, wavelength, pitch):
    """FFT energy inside existing propagator's rectangular bandlimit mask.

    Assumes a unit-amplitude SLM field on a periodic discrete computational
    grid. This measures numerical spectral filtering, not physical efficiency.
    """
    h, w = phase.shape
    fy = np.fft.fftfreq(h, d=pitch)[:, None]
    fx = np.fft.fftfreq(w, d=pitch)[None, :]
    q = wavelength**-2 - fx**2 - fy**2
    fft_energy = np.abs(np.fft.fft2(np.exp(1j * phase)))**2
    full_energy = float(fft_energy.sum())
    rows = []
    for z in depths:
        limx = 1 / (wavelength * np.sqrt(1 + (2*abs(z)/(w*pitch))**2))
        limy = 1 / (wavelength * np.sqrt(1 + (2*abs(z)/(h*pitch))**2))
        retained = (q >= 0) & (np.abs(fx) <= limx) & (np.abs(fy) <= limy)
        rows.append((float(z), float(np.mean(retained)),
                     float(fft_energy[retained].sum() / max(full_energy, 1e-30))))
    return rows


def run(manifest, checkpoint, out, subjects, alpha=0.1, lr=0.05,
        budgets=(20, 40, 80), axis=2, foreground_threshold=0.2):
    if len(set(subjects)) != len(subjects) or not subjects:
        raise ValueError('Specify one or more unique validation subjects')
    if not (np.isfinite(alpha) and 0 < alpha <= 2 and np.isfinite(lr) and lr > 0):
        raise ValueError('Invalid edge weight or learning rate')
    if axis not in (0, 1, 2) or not 0 < foreground_threshold < 1:
        raise ValueError('Invalid MRI axis or target threshold')
    if not budgets or any(b < 1 for b in budgets):
        raise ValueError('Positive iteration budgets required')
    budgets = sorted(set(budgets))
    torch.set_num_threads(min(4, torch.get_num_threads()))
    validations = {r['subject_id']: r for r in read_manifest(manifest)
                   if r['split'] == 'validation'}
    if any(s not in validations for s in subjects):
        raise ValueError('All requested subjects must be from the validation split')
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if weights['model_name'] != 'phase_cnn':
        raise ValueError('Expected frozen PhaseCNN checkpoint')
    if tuple(float(x) for x in weights['depths_m']) != tuple(DEPTHS):
        raise ValueError('Checkpoint depth geometry mismatch')
    for field, expected in (('wavelength_m', WAVELENGTH_M),
                            ('pixel_pitch_m', PITCH_M)):
        if not np.isclose(float(weights[field]), expected, rtol=1e-8, atol=0):
            raise ValueError('Checkpoint optical mismatch: ' + field)
    size = int(weights['size'])
    model = make_model('phase_cnn').cpu().eval()
    model.load_state_dict(weights['model'], strict=True)
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    regional_rows, spectral_rows = [], []
    for subject in subjects:
        record = validations[subject]
        volume, _ = load_volume(record['path'])
        slices, indices = build_target_planes(volume, axis=axis, size=size)
        target = target_scaled(slices)
        wanted = target.detach().cpu().numpy()
        with torch.no_grad():
            starting_phase = model(torch.from_numpy(slices)[None])[0].detach()
        traced = {
            'intensity_only': optimize_trace(starting_phase, target,
                                             max(budgets), lr, 0., budgets),
            'edge_aware': optimize_trace(starting_phase, target,
                                         max(budgets), lr, alpha, budgets)
        }
        for method, traces in traced.items():
            for step, (pred, phase, seconds) in traces.items():
                bandlim = bandlimit_energy_fraction(
                    phase, DEPTHS, WAVELENGTH_M, PITCH_M)
                for k, z in enumerate(DEPTHS):
                    _, support, retained_energy = bandlim[k]
                    spectral_rows.append({'subject_id':subject, 'method':method,
                        'iterations':step, 'depth_m':z,
                        'fraction_frequency_bins_retained':support,
                        'source_fft_energy_fraction_retained':retained_energy})
                    for region, mask in region_masks(
                            wanted[k], threshold=foreground_threshold).items():
                        mse, edge_r, direction = grad_stats(pred[k], wanted[k], mask)
                        regional_rows.append({'subject_id':subject,
                            'scan_sha256':record['sha256'], 'slice_index':indices[k],
                            'method':method, 'iterations':step, 'depth_m':z,
                            'region':region, 'pixels':int(mask.sum()),
                            'region_mse':mse,
                            'gradient_magnitude_pearson':edge_r,
                            'gradient_direction_cosine':direction,
                            'whole_plane_mse':float(np.mean((pred[k]-wanted[k])**2)),
                            'cpu_seconds_excluding_cnn':seconds})
        # Shared per-depth grayscale normalization. The optical display target
        # and all four simulated reconstructions use identical contrast scales.
        fig, axes = plt.subplots(5, 3, figsize=(12, 17), layout='constrained')
        for k, z in enumerate(DEPTHS):
            images = [wanted[k],
                traced['intensity_only'][budgets[0]][0][k],
                traced['edge_aware'][budgets[0]][0][k],
                traced['intensity_only'][budgets[-1]][0][k],
                traced['edge_aware'][budgets[-1]][0][k]]
            vmax = max(float(np.percentile(im, 99.5)) for im in images)
            titles = ['Acquired MRI target',
                f'Intensity-only {budgets[0]} steps',
                f'Edge-aware {budgets[0]} steps',
                f'Intensity-only {budgets[-1]} steps',
                f'Edge-aware {budgets[-1]} steps']
            for row, (image, title) in enumerate(zip(images, titles)):
                axes[row, k].imshow(image, cmap='gray', vmin=0, vmax=max(vmax,1e-8))
                axes[row, k].set_title(f'{title} | {z*1000:g} mm', fontsize=10)
                axes[row, k].set_xticks([])
                axes[row, k].set_yticks([])
        fig.suptitle(subject + ': acquired MRI targets / simulated optical intensities')
        fig.savefig(output / f'{subject}_convergence.png', dpi=180)
        plt.close(fig)
        print(f'{subject}: optical sampling, regional fidelity and convergence saved',
              flush=True)
    for name, rows in [('regional_fidelity.csv', regional_rows),
                       ('spectral_bandlimit.csv', spectral_rows)]:
        with (output / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {'status':'real acquired IXI validation MRI targets; simulated CGH',
        'subjects':subjects, 'iteration_checkpoints':budgets, 'alpha':alpha,
        'learning_rate':lr, 'axis':axis,
        'target_intensity_foreground_threshold':foreground_threshold,
        'checkpoint_sha256':digest(checkpoint),
        'manifest_sha256':digest(manifest),
        'test_split_accessed_by_this_script':False,
        'historical_note':'Initial PhaseCNN training already evaluated test MSE once; that test split is not strictly untouched.',
        'limitations':[
            'Regions are intensity-threshold masks, not anatomical segmentations.',
            'Gradient directional cosine and intensity MSE are descriptive, not clinical accuracy.',
            'FFT spectral retention estimates numerical bandlimiting, not measured diffraction efficiency.',
            'Scalar angular-spectrum model uses periodic FFT boundaries; no physical SLM or bench validation.',
            'No synthetic MRI; prescribed targets are derived from actual acquired IXI MRI.'
        ]}
    (output/'run_info.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--subjects', nargs='+', default=['IXI-002', 'IXI-337', 'IXI-373'])
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=0.05)
    parser.add_argument('--steps', nargs='+', type=int, default=[20, 40, 80])
    parser.add_argument('--axis', type=int, default=2)
    parser.add_argument('--foreground-threshold', type=float, default=0.2)
    args = parser.parse_args()
    run(args.manifest, args.checkpoint, args.out, args.subjects, args.alpha,
        args.lr, tuple(args.steps), args.axis, args.foreground_threshold)

"""Reproduce the geometry-level comparison and interior stress analysis.

python transfer_check.py FROZEN_RUN PREPARED_ARCHIVE NEW_PRIVATE_DIRECTORY
Run from the study repository with NumPy, pandas, SciPy, scikit-learn and PyTorch.
Inputs are read only. The output CSVs contain restricted per-state measurements.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ataa_surrogate.inference import load_run_bundle, predict_raw
from ataa_surrogate.tensors import first_principal, DYNE_CM2_TO_KPA


def principal(y):
    return first_principal(y[:, :8124], scale=DYNE_CM2_TO_KPA, batch_size=256)


def main(run, archive, dest):
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    split = np.load(run / 'splits/grouped_split.npz')
    tr, va, te = (split[name] for name in ('train', 'val', 'test'))
    groups = split['groups']
    sets = [set(groups[i]) for i in (tr, va, te)]
    assert [len(g) for g in sets] == [359, 40, 100]
    assert len(set.union(*sets)) == 499
    y = np.load(run / 'data/sim_outputs_full.npy', mmap_mode='r')
    x = np.loadtxt(archive / '3.Inputs_Outputs/sim_inputs_coupled_extended.txt',
                   delimiter=',').astype('float32')
    ps = archive / '7.PSdatabase/3.Inputs_outputs'
    xp = np.loadtxt(ps / 'ps_sim_inputs_coupled.txt', delimiter=',').astype('float32')
    yp = np.loadtxt(ps / 'ps_sim_outputs_coupled.txt', delimiter=',', dtype='float32')
    ok = np.isfinite(yp).all(1)
    _, gid, n = np.unique(xp[ok, :6], axis=0, return_inverse=True, return_counts=True)
    assert len(n) == 87 and (n == 20).all()
    interior = ~np.load(run / 'outputs/boundary_mask.npy')
    assert interior.sum() == 1271
    # Match the polynomial POD comparator in analysis/scripts/baselines.py.
    scale = StandardScaler().fit(x[tr])
    poly = PolynomialFeatures(2, include_bias=False)
    design = poly.fit_transform(scale.transform(x[tr]))
    stress = y[tr, :8124]
    pod = PCA(n_components=64, random_state=42).fit(stress)
    reg = LinearRegression().fit(design, pod.transform(stress))
    del stress
    summary = {}
    for domain, rows, g, inputs, target in [
        ('grouped', te, groups[te], x[te], y[te, :8124]),
        ('patient', np.flatnonzero(ok), gid, xp[ok], yp[ok, :8124])
    ]:
        ref = principal(target)
        frame = pd.DataFrame(dict(source_row=rows, geometry=g))
        frame['ref'] = np.percentile(ref[:, interior], 95, axis=1)
        fields = pod.inverse_transform(reg.predict(poly.transform(scale.transform(inputs))))
        frame['pod_mae'] = np.abs(principal(fields) - ref).mean(1, dtype='float64')
        del fields
        estimates = []
        for seed in range(42, 47):
            name = 'cardiac_grouped_free_seed' + str(seed)
            pred = (np.load(run / 'models' / (name + '_pred_test.npy'), mmap_mode='r')
                    if domain == 'grouped' else predict_raw(load_run_bundle(run / 'models', name), inputs))
            s = principal(pred)
            estimates.append(np.percentile(s[:, interior], 95, axis=1))
            if seed == 42:
                old = pd.read_csv(run / 'outputs' / ('principal_' + domain + '.csv'))
                np.testing.assert_array_equal(rows, old.source_row)
                frame['dnn_mae'] = np.abs(s - ref).mean(1, dtype='float64')
                np.testing.assert_allclose(frame.dnn_mae, old.mae, atol=1e-4, rtol=1e-5)
                peak = pd.read_csv(run / 'outputs' / ('pws_' + domain + '.csv'))
                np.testing.assert_array_equal(rows, peak.source_row)
                np.testing.assert_allclose(s.max(1) - ref.max(1),
                                           peak.difference_predicted_minus_reference_kpa, atol=0.002)
        frame['estimate'] = np.mean(estimates, axis=0)
        frame['spread'] = np.std(estimates, axis=0, ddof=0)
        frame['error'] = (frame.estimate - frame.ref).abs()
        assert (frame.spread > 0).all()
        # Descriptive rescaling only. The synthetic rows also define the multipliers.
        if domain == 'grouped':
            fixed = np.quantile(frame.error, .95)
            factor = np.quantile(frame.error / frame.spread, .95)
            summary.update(fixed_kpa=float(fixed), multiplier=float(factor))
        frame['raw'] = frame.error <= 1.96 * frame.spread
        frame['rescaled'] = frame.error <= factor * frame.spread
        frame['fixed'] = frame.error <= fixed
        # A diagnostic matched on the predictions in each domain, without using FE
        # outcomes to choose the width. This is separate from the calibration fit.
        width = float(frame.spread.to_numpy(dtype='float64').mean() * factor)
        frame['matched'] = frame.error <= width
        frame.to_csv(dest / (domain + '.csv'), index=False)
        med = frame.groupby('geometry').median()
        delta = med.dnn_mae - med.pod_mae
        summary[domain] = dict(
            n=len(frame), geometries=len(med), medians=med[['dnn_mae', 'pod_mae', 'spread', 'error']].median().to_dict(),
            paired_difference_kpa=float(delta.median()), dnn_lower=int((delta < 0).sum()),
            paired_quartiles_kpa=delta.quantile([.25, .75]).tolist(),
            rho=float(spearmanr(med.spread, med.error).statistic),
            pooled_pod_mae=float(frame.pod_mae.median()),
            coverage=frame[['raw', 'rescaled', 'fixed', 'matched']].mean().to_dict(),
            counts=frame[['raw', 'rescaled', 'fixed', 'matched']].sum().to_dict(),
            mean_rescaled_halfwidth=width)
        print(domain, summary[domain], flush=True)
    (dest / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

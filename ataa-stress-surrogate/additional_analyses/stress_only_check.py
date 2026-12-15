"""One matched stress-only sensitivity run. Use a new private destination each time.

Usage: python stress_only_check.py FROZEN_RUN PREPARED_ARCHIVE NEW_DIRECTORY
Requires the ataa-stress-surrogate source in this repository. Outputs stay private.
"""
from pathlib import Path
import copy
import json
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ataa_surrogate.losses import group_balanced_ghazi_weights, weighted_mse
from ataa_surrogate.model import SurrogateMLP
from ataa_surrogate.scaling import load_training_scalers, standardise_inputs
from ataa_surrogate.tensors import first_principal, DYNE_CM2_TO_KPA
from ataa_surrogate.metrics import per_sample_field_metrics


def main(run, archive, dest):
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    split = np.load(run / 'splits/grouped_split.npz')
    scaler = load_training_scalers(run / 'models', 'cardiac_grouped_free_seed42')
    x = np.loadtxt(archive / '3.Inputs_Outputs/sim_inputs_coupled_extended.txt',
                   delimiter=',').astype('float32')
    y = np.load(run / 'data/sim_outputs_full.npy', mmap_mode='r')[:, :8124]
    idx = split['train']
    mu, sd = scaler.output_mean[:8124], scaler.output_scale[:8124]
    raw_sd = y[idx].std(0)
    np.testing.assert_allclose(raw_sd + 1e-8, sd, rtol=2e-6)
    np.testing.assert_allclose(y[idx].mean(0), mu, rtol=2e-6, atol=1e-5)
    w = torch.from_numpy(group_balanced_ghazi_weights(raw_sd, sd, [8124]))

    def data(rows):
        return TensorDataset(torch.from_numpy(standardise_inputs(x[rows], scaler)),
                             torch.from_numpy((y[rows] - mu) / sd))

    train = DataLoader(data(idx), batch_size=400, shuffle=True,
                       generator=torch.Generator().manual_seed(42))
    val = DataLoader(data(split['val']), batch_size=400)
    model = SurrogateMLP(out_dim=8124)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5)
    best = float('inf')
    history = []
    for epoch in range(1, 153):
        start = time.monotonic()
        model.train()
        for inputs, target in train:
            opt.zero_grad()
            loss = weighted_mse(model(inputs), target, w)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = sum(weighted_mse(model(a), b, w).item() * len(a) for a, b in val) / len(val.dataset)
        assert np.isfinite(score)
        schedule.step(score)
        history.append(score)
        print(epoch, score, round(time.monotonic() - start, 2), flush=True)
        if score < best:
            best, chosen, state = score, epoch, copy.deepcopy(model.state_dict())
        elif epoch - chosen >= 15:
            break

    torch.save(state, dest / 'stress_only.pth')
    model.load_state_dict(torch.load(dest / 'stress_only.pth', weights_only=True))
    results = dict(seed=42, run=run.name, torch=torch.__version__, numpy=np.__version__,
                   best_epoch=chosen, validation_history=history)
    ps = archive / '7.PSdatabase/3.Inputs_outputs'
    xp = np.loadtxt(ps / 'ps_sim_inputs_coupled.txt', delimiter=',').astype('float32')
    yp = np.loadtxt(ps / 'ps_sim_outputs_coupled.txt', delimiter=',', dtype='float32')
    good = np.isfinite(yp).all(1)
    test = split['test']
    for label, inputs, target, rows in [
        ('grouped', x[test], y[test], test),
        ('patient', xp[good], yp[good, :8124], np.flatnonzero(good))
    ]:
        with torch.no_grad():
            pred = model(torch.from_numpy(standardise_inputs(inputs, scaler))).numpy() * sd + mu
        metrics = per_sample_field_metrics(first_principal(pred, scale=DYNE_CM2_TO_KPA),
                                           first_principal(target, scale=DYNE_CM2_TO_KPA))
        np.savez(dest / (label + '.npz'), source_row=rows, **metrics)
        results[label] = {k: float(np.median(metrics[k])) for k in ('mae', 'relL2', 'R2')}
        print(label, results[label])
    (dest / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

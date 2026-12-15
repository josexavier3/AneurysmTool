"""Plot aggregate comparisons from transfer_check.py (Figures 5 and 8).

Argument: the private result directory written by transfer_check.py, or set ATAA_TRANSFER.
"""
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from style_cm import SYNTHETIC, PATIENT, TEXT_WIDTH, fixed_axis, panel_label, use_cm_style

TRANSFER = os.environ.get("ATAA_TRANSFER")


def main(directory):
    use_cm_style(9, fixed_width=True)
    domains = [('grouped', SYNTHETIC, 'o', 'Synthetic'), ('patient', PATIENT, '^', 'Imaging-derived')]
    panels = []
    for _ in range(2):
        fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.81))
        panels.append((fig, *axes))
    (pair, same, differences), (uq, ranking, coverage) = panels
    handles = []
    plotted = {key: [] for key in ('pod', 'dnn', 'delta', 'spread', 'error', 'coverage')}
    same.set_position([.085, .253, .32, .622])
    same.set_aspect("equal", adjustable="box")
    differences.set_position([.57, .253, .41, .622])
    same.plot([0, 15], [0, 15], color='0.4', ls='--', lw=.8)
    differences.axhline(0, color='0.35', lw=.8, ls='--')
    for index, (domain, colour, marker, name) in enumerate(domains):
        data = pd.read_csv(directory / (domain + '.csv'))
        g = data.groupby('geometry').median()
        style = dict(s=11, marker=marker, c=colour, linewidths=.22, edgecolors="white", alpha=.82)
        same.scatter(g.pod_mae, g.dnn_mae, **style)
        delta = np.sort(g.dnn_mae - g.pod_mae)
        differences.plot(np.linspace(0, 100, len(g)), delta, color=colour,
                         marker=marker, markevery=10, markersize=3.0, clip_on=False)
        ranking.scatter(g.spread, g.error, **style)
        rates = 100 * data[['raw', 'fixed', 'rescaled', 'matched']].mean()
        bars = coverage.bar(np.arange(4) + (index - .5) * .425, rates, .38, color=colour)
        coverage.bar_label(bars, fmt='%.1f', fontsize=8, padding=2)
        handles.append(Line2D([], [], color=colour, marker=marker, label=name, markersize=4))
        for key, values in (('pod', g.pod_mae), ('dnn', g.dnn_mae), ('delta', delta),
                            ('spread', g.spread), ('error', g.error), ('coverage', rates)):
            plotted[key].append(values)
    panel_label(same, 'a', 'MAE by geometry')
    fixed_axis(same, 'x', 0, 15, 3, *plotted['pod'])
    fixed_axis(same, 'y', 0, 15, 3, *plotted['dnn'])
    same.set(xlabel='Quadratic POD [kPa]', ylabel='DNN [kPa]')
    panel_label(differences, 'b', 'Paired differences')
    fixed_axis(differences, 'x', 0, 100, 25)
    fixed_axis(differences, 'y', -3, 1, 0.5, *plotted['delta'])
    differences.set(xlabel='Geometry rank [%]', ylabel='DNN minus POD [kPa]')
    panel_label(ranking, 'a', 'Stress percentile $Q$')
    fixed_axis(ranking, 'x', 0, 2.5, 0.5, *plotted['spread'])
    fixed_axis(ranking, 'y', 0, 10, 2, *plotted['error'])
    ranking.set(xlabel='Ensemble spread [kPa]', ylabel='Absolute error [kPa]')
    panel_label(coverage, 'b', 'Coverage across states')
    ranking.set_position([.08, .253, .314, .622])
    coverage.set_position([.529, .253, .46, .622])
    fixed_axis(coverage, 'y', 0, 100, 25, *plotted['coverage'])
    coverage.set_ylabel('Coverage [%]')
    coverage.set_xticks(range(4), [r'$1.96s_Q$', 'Fixed', 'Rescaled', 'Matched'])
    coverage.grid(False, axis='x')
    coverage.set_xlim(-.52, 3.52)
    coverage.axhline(95, color='0.3', linestyle='--', lw=.8, zorder=0)
    newfigs_dir = Path(__file__).resolve().parent
    for fig, stem in [(pair, 'Figure05_paired'), (uq, 'Figure08_interior')]:
        if fig is uq:
            for handle in handles:
                handle.set_linestyle('none')
        fig.legend(handles=handles, loc='lower center', ncol=2)
        for extension in ('pdf', 'png'):
            fig.savefig(newfigs_dir / f'{stem}.{extension}')
        plt.close(fig)
    print('wrote Figure05_paired and Figure08_interior')


if __name__ == '__main__':
    if len(sys.argv) < 2 and not TRANSFER:
        sys.exit("usage: python fig_transfer_checks.py TRANSFER_DIRECTORY (or set ATAA_TRANSFER)")
    main(Path(sys.argv[1] if len(sys.argv) > 1 else TRANSFER))

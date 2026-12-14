"""Force error of the four models at the Transition1x transition states against N_FOD (paper 3.1), in the design
of pipeline/plot_errors_linear_v6.py (same axes, colours, running median and cap).

Model against the OMol25 label (results/model_sp_ts_all.csv, f_mae), N_FOD at the same structure (column nfod),
spin class from our calculation (results/label_all.csv, class_ours). The 16 TS where our run did not finish have
no class and are not drawn.

Output figures/paper/v6_t1x_forces.{png,pdf}

    python pipeline/plot_t1x_forces_v6.py
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
OUT = os.path.join(REPO, 'figures', 'paper')
INK, INK2, GRID = '#1f1f1e', '#5f5e58', '#e4e3df'
M = ('esen', 'uma-s', 'uma-m', 'mace-omol')
LABEL = {'esen': 'eSEN', 'uma-s': 'UMA-S', 'uma-m': 'UMA-M', 'mace-omol': 'MACE-OMol'}
SPIN = {'cs': ('Closed-shell', '#2a78d6'), 'bs': ('Broken-symmetry', '#eb6834')}
GRIDX = np.linspace(0, 2.8, 141)
CAP = 100
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans'})

rows = [r for r in csv.DictReader(open(f'{RES}/model_sp_ts_all.csv')) if r['f_mae']]
spin = {r['rxn']: r['class_ours'] for r in csv.DictReader(open(f'{RES}/label_all.csv')) if r['status'] == 'ok'}


def running(x, y, half=0.1, nmin=15):
    out = []
    for g in GRIDX:
        sel = np.abs(x - g) <= half
        if sel.sum() >= nmin:
            out.append((g, *np.percentile(y[sel], [25, 50, 75])))
    return np.array(out).T if out else np.empty((4, 0))


fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.6), sharex=True, sharey=True)
fig.suptitle('Force error: model vs OMol25 label at the Transition1x transition state', x=0.06, ha='left', fontsize=11)
for ax, m in zip(axs.flat, M):
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(LABEL[m], fontsize=10, loc='left')
    for sp, (lab, col) in SPIN.items():
        R = [r for r in rows if r['model'] == m and spin.get(r['rxn']) == sp]
        x = np.array([float(r['nfod']) for r in R])
        y = np.array([1000 * float(r['f_mae']) for r in R])
        inside = y <= CAP
        ax.scatter(x[inside], y[inside], s=4, color=col, alpha=0.12, lw=0, rasterized=True)
        ax.scatter(x[~inside], np.full((~inside).sum(), CAP * 0.985), s=16, marker='^', color=col, alpha=0.7, lw=0)
        g, q1, med, q3 = running(x, y)
        ax.fill_between(g, q1, np.minimum(q3, CAP), color=col, alpha=0.18, lw=0)
        ax.plot(g, med, color=col, lw=2.2, label=lab)
    ax.set_xlim(-0.05, 2.85)
    ax.set_ylim(0, CAP)
axs.flat[0].legend(frameon=False, fontsize=8.5, loc='upper left')
for ax in axs[:, 0]:
    ax.set_ylabel('Force error vs OMol25 label\n(mean abs. component, meV/Å)')
for ax in axs[1]:
    ax.set_xlabel(r'$N_\mathrm{FOD}$ at the Transition1x transition state')
fig.text(0.99, 0.005, f'Line: running median; band: middle half of reactions; triangles: reactions above {CAP}.',
         ha='right', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.96))
for ext in ('pdf', 'png'):
    fig.savefig(f'{OUT}/v6_t1x_forces.{ext}', dpi=200, bbox_inches='tight')
print('wrote v6_t1x_forces')

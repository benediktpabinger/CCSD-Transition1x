"""Table of contents graphic for the JCIM manuscript (3.25 in x 1.75 in).

Force error of the four OMol25 models against their DFT reference, relative to the median of each model at low
multireference character (closed-shell, N_FOD < 0.2), pooled over the models, against N_FOD at the same structure:
  Transition1x transition states  results/model_sp_ts_all.csv (reference: OMol25 label), class from label_all.csv
  located transition states       results/d37_forces.csv (reference: our DFT), N_FOD from fod_model_ts.csv
Lines: running median, window N_FOD +- 0.1, at least 15 structures per model-pooled window.

Output figures/paper/toc_v7.{pdf,png}

    python pipeline/plot_toc_v7.py
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
M = ('esen', 'uma-s', 'uma-m', 'mace-omol')
INK, INK2 = '#1f1f1e', '#5f5e58'
C_T1X, C_LOC = '#8a8983', '#7b3fb5'

ours = {r['rxn']: r['class_ours'] for r in csv.DictReader(open(f'{RES}/label_all.csv')) if r['status'] == 'ok'}
nf = {(r['model'], r['rxn']): float(r['nfod_model_ts']) for r in csv.DictReader(open(f'{RES}/fod_model_ts.csv'))}
T = [r for r in csv.DictReader(open(f'{RES}/model_sp_ts_all.csv')) if r['f_mae']]
F = list(csv.DictReader(open(f'{RES}/d37_forces.csv')))


def pooled(points):
    """points: {model: [(nfod, error, is_low)]} -> arrays of N_FOD and error relative to the low-group median."""
    x, y = [], []
    for m in M:
        low = np.median([e for n, e, lo in points[m] if lo])
        x += [n for n, e, lo in points[m]]
        y += [e / low for n, e, lo in points[m]]
    return np.array(x), np.array(y)


def running(x, y, grid):
    out = []
    for g in grid:
        s = y[np.abs(x - g) <= 0.1]
        out.append(np.median(s) if len(s) >= 60 else np.nan)   # 60 pooled = 15 per model
    return np.array(out)


t1x = {m: [(float(r['nfod']), float(r['f_mae']), float(r['nfod']) < 0.2 and ours.get(r['rxn']) == 'cs')
           for r in T if r['model'] == m] for m in M}
loc = {m: [(nf[(m, r['rxn'])], float(r['f_err_mae']), nf[(m, r['rxn'])] < 0.2 and abs(float(r['s2'])) <= 0.05)
           for r in F if r['model'] == m] for m in M}
grid = np.linspace(0.05, 1.3, 126)

plt.rcParams.update({'font.size': 7, 'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(3.25, 1.75))
ends = {}
for name, pts, col in (('t1x', t1x, C_T1X), ('loc', loc, C_LOC)):
    x, y = pooled(pts)
    med = running(x, y, grid)
    ax.plot(grid, med, color=col, lw=2.2, solid_capstyle='round')
    ends[name] = np.nanmax(med)
ax.axhline(1, color=INK2, lw=0.6, ls=(0, (2, 2)))
ax.set_xlim(0, 1.32)
ax.set_ylim(0, 1.08 * ends['loc'])
ax.set_xticks([0, 0.5, 1.0])
ax.set_yticks([1, 2, 4, 6])
ax.set_yticklabels(['1×', '2×', '4×', '6×'])
ax.set_xlabel('multireference character ($N_\\mathrm{FOD}$)', labelpad=1)
ax.set_ylabel('model error vs. DFT', labelpad=2)
ax.text(0.93, 4.6, 'transition states\nlocated by the model', color=C_LOC, ha='right', va='center', fontsize=6.5, fontweight='bold')
ax.text(1.30, 0.45, 'transition states in the training data', color=C_T1X, ha='right', va='center', fontsize=6.5, fontweight='bold')
ax.tick_params(length=2, pad=2)
fig.subplots_adjust(left=0.13, right=0.99, top=0.97, bottom=0.21)
os.makedirs(f'{REPO}/figures/paper', exist_ok=True)
fig.savefig(f'{REPO}/figures/paper/toc_v7.pdf')
fig.savefig(f'{REPO}/figures/paper/toc_v7.png', dpi=600)
print('ends', ends)

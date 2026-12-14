"""Table of contents graphic for the JCIM manuscript (3.25 in x 1.75 in). A schematic, no data.

Left: a box of unordered transition states. Arrow: sort by N_FOD. Right: four transition states in rows from low
to high multireference character (bond intact, intact, stretched, broken with two opposite spins). Each is
evaluated with DFT and with the ML model; the two energies are marked on a horizontal axis and their difference
(Delta, exaggerated) grows from row to row. The molecules are drawn by hand and are not structures of the dataset.

Output figures/paper/toc_v8.{pdf,png}

    python pipeline/plot_toc_v8.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
INK, INK2, CARD = '#1f1f1e', '#5f5e58', '#f4f3ef'
BLUE, ORANGE, PURPLE = '#2a78d6', '#eb6834', '#7b3fb5'
ATOM = {'C': '#4a4a48', 'O': '#d64545', 'N': '#3b6fd1', 'H': '#c9c8c3'}
cmap = LinearSegmentedColormap.from_list('mr', [BLUE, ORANGE])
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'mathtext.fontset': 'dejavusans'})

fig = plt.figure(figsize=(3.25, 1.75))
ax = fig.add_axes([0, 0, 1, 1])
ax.axis('off')
ax.set_aspect('equal')


def glyph(cx, cy, d, kind, s, rot=0.0, hetero='N', spins=False):
    """Small molecule with a central C-C bond of length d: 's' single, 'd' dashed (stretched), None broken."""
    a = [('C', 0.0, 0.0), ('C', 0.20, 0.09), ('C', 0.20 + d, 0.09), (hetero, 0.40 + d, 0.0), ('H', -0.10, 0.11),
         ('H', 0.20, 0.26), ('H', 0.20 + d, 0.26)]
    b = [(0, 1, 's'), (1, 2, kind), (2, 3, 's'), (0, 4, 's'), (1, 5, 's'), (2, 6, 's')]
    P = np.array([[x, y] for _, x, y in a]) - [(0.40 + d) / 2, 0.08]
    c, si = np.cos(rot), np.sin(rot)
    P = s * P @ np.array([[c, si], [-si, c]]) + [cx, cy]
    R = {'C': 0.06 * s, 'O': 0.056 * s, 'N': 0.056 * s, 'H': 0.037 * s}
    for i, j, k in b:
        if k is not None:
            ax.plot(P[[i, j], 0], P[[i, j], 1], color=INK2, lw=1.3 if k == 's' else 0.9,
                    ls='-' if k == 's' else (0, (1.0, 1.0)), zorder=2, solid_capstyle='round')
    for (el, _, _), p in zip(a, P):
        ax.add_patch(plt.Circle(p, R[el], color=ATOM[el], lw=0, zorder=3))
    if spins:
        for i, t in ((1, '↑'), (2, '↓')):
            ax.text(P[i, 0], P[i, 1] - 0.14 * s, t, color=ORANGE, fontsize=9 * s, fontweight='bold', ha='center', va='center')


def arrow(a, b, lw=0.9, ms=6):
    ax.annotate('', xy=b, xytext=a, arrowprops=dict(arrowstyle='-|>', color=INK2, lw=lw, shrinkA=0, shrinkB=0,
                                                    mutation_scale=ms), zorder=6)


def chip(cx, cy, txt, fc, col):
    ax.add_patch(FancyBboxPatch((cx - 0.085, cy - 0.045), 0.17, 0.09, boxstyle='round,pad=0.012', fc=fc, ec=col, lw=0.7, zorder=3))
    ax.text(cx, cy, txt, fontsize=4.4, ha='center', va='center', color=col, fontweight='bold', zorder=4)


# unordered transition states; the arrow sorts them
ax.text(0.35, 1.66, 'transition states', fontsize=5.0, ha='center', va='center', fontweight='bold')
ax.add_patch(FancyBboxPatch((0.09, 0.17), 0.52, 1.33, boxstyle='round,pad=0.05', fc='white', ec=INK, lw=1.0))
for cx, cy, d, k, rot, het in ((0.23, 1.36, 0.34, 'd', 0.45, 'N'), (0.49, 1.20, 0.22, 's', -1.2, 'O'),
                               (0.23, 0.98, 0.30, 'd', -0.35, 'O'), (0.47, 0.79, 0.24, 's', 0.3, 'N'),
                               (0.25, 0.57, 0.26, 's', 2.4, 'N'), (0.46, 0.33, 0.32, 'd', -0.2, 'O')):
    glyph(cx, cy, d, k, 0.31, rot=rot, hetero=het)
arrow((0.70, 0.84), (0.94, 0.84))
ax.text(0.82, 0.95, 'sort by', fontsize=5.0, ha='center', va='center', color=INK2)
ax.text(0.82, 0.73, '$N_\\mathrm{FOD}$', fontsize=5.4, ha='center', va='center', color=INK2)

# multireference character, low at the top
xb, yt, yl = 1.02, 1.58, 0.22
ax.imshow(np.linspace(0, 1, 256)[:, None], extent=(xb, xb + 0.05, yl, yt), cmap=cmap, aspect='auto', zorder=1, origin='upper')
ax.fill([xb - 0.025, xb + 0.025, xb + 0.075], [yl, yl - 0.09, yl], color=ORANGE, lw=0)
ax.text(xb + 0.025, 1.67, 'low', color=BLUE, fontsize=5.4, ha='center', va='center', fontweight='bold')
ax.text(xb + 0.025, 0.07, 'high', color=ORANGE, fontsize=5.4, ha='center', va='center', fontweight='bold')
ax.text(xb + 0.12, 0.90, 'multireference character', color=INK2, fontsize=4.6, ha='center', va='center', rotation=90)

# one row per transition state: molecule -> DFT and ML -> the two energies and their difference
x0, xE = 1.21, 2.30
rows = zip((1.47, 1.10, 0.73, 0.36), (0.22, 0.26, 0.33, 0.42), ('s', 's', 'd', None), ('O', 'N', 'O', 'N'),
           (False, False, False, True), (0.03, 0.13, 0.36, 0.72))
for yc, d, k, het, sp, gap in rows:
    ax.add_patch(FancyBboxPatch((x0, yc - 0.155), 1.96, 0.31, boxstyle='round,pad=0.015', fc=CARD, ec='none', zorder=0))
    glyph(x0 + 0.30, yc - 0.01, d, k, 0.42, hetero=het, spins=sp)
    for dy in (0.075, -0.075):
        ax.plot([x0 + 0.60, x0 + 0.68], [yc, yc + dy], color=INK2, lw=0.7, zorder=2)
    chip(x0 + 0.78, yc + 0.075, 'DFT', '#e2e1dc', INK)
    chip(x0 + 0.78, yc - 0.075, 'ML', '#ece2f5', PURPLE)
    ax.plot([x0 + 0.88, xE], [yc + 0.075, yc + 0.075], color=INK, lw=0.5, zorder=1)
    ax.plot([x0 + 0.88, xE], [yc - 0.075, yc - 0.075], color=PURPLE, lw=0.5, zorder=1)
    ax.plot([xE, xE], [yc + 0.015, yc + 0.135], color=INK, lw=2.0, solid_capstyle='butt', zorder=3)
    ax.plot([xE, xE], [yc - 0.135, yc + 0.015], color=INK, lw=0.5, ls=(0, (1.5, 1.5)), zorder=2)
    ax.plot([xE + gap, xE + gap], [yc - 0.135, yc - 0.015], color=PURPLE, lw=2.0, solid_capstyle='butt', zorder=3)
    ax.fill_between([xE, xE + gap], yc - 0.135, yc - 0.015, color=PURPLE, alpha=0.20, lw=0, zorder=1)
    if gap > 0.1:
        ax.text(xE + gap / 2, yc - 0.075, 'Δ', fontsize=4.5 + 4.5 * gap, color=PURPLE, fontweight='bold',
                ha='center', va='center', zorder=4)
ax.text(xE - 0.02, 1.685, 'energy', fontsize=4.8, color=INK2, ha='left', va='center')
arrow((xE + 0.27, 1.685), (xE + 0.55, 1.685), lw=0.6, ms=4)

ax.set_xlim(0, 3.25)
ax.set_ylim(0, 1.75)
os.makedirs(f'{REPO}/figures/paper', exist_ok=True)
fig.savefig(f'{REPO}/figures/paper/toc_v8.pdf')
fig.savefig(f'{REPO}/figures/paper/toc_v8.png', dpi=600)

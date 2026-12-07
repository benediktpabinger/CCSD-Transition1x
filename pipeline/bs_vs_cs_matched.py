"""Paper 3.2/3.3: spin class at equal multireference character, at the located transition states.

In 0.4 <= N_FOD < 0.9 both spin classes occur. Per model and quantity (force error f_err_mae in meV/A,
absolute barrier error in meV, floored at 0.1 meV for the logarithm):
  median N_FOD of each class                                          (Table 2, last column)
  regression    log(error) = a + c * N_FOD + d * BS; factor = exp(d), 95 % bootstrap CI (3000, seed 0)
  matched pairs each closed-shell TS with the nearest unused broken-symmetry TS within 0.05 in N_FOD;
                median ratio BS/CS, 95 % bootstrap CI over pairs
Spin class: |<S^2>| > 0.05 of our DFT at the located TS (d37_forces.csv).

Input   results/fod_model_ts.csv, d37_forces.csv, d40_barriers.csv
Output  results/bs_vs_cs_matched.csv

    python pipeline/bs_vs_cs_matched.py
"""
import csv
import os

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
nf = {(r['model'], r['rxn']): float(r['nfod_model_ts']) for r in csv.DictReader(open(f'{RES}/fod_model_ts.csv'))}
F = {(r['model'], r['rxn']): r for r in csv.DictReader(open(f'{RES}/d37_forces.csv'))}
B = {(r['model'], r['rxn']): abs(float(r['error_mev'])) for r in csv.DictReader(open(f'{RES}/d40_barriers.csv'))}
rng = np.random.default_rng(0)


def bs(k):
    return abs(float(F[k]['s2'])) > 0.05


def fit(x, b, y):
    X = np.c_[np.ones_like(x), x, b]
    return np.exp(np.linalg.lstsq(X, np.log(y), rcond=None)[0][2])


out = []
for m in ('esen', 'uma-s', 'uma-m', 'mace-omol'):
    K = [k for k in F if k[0] == m and 0.4 <= nf[k] < 0.9]
    for q, get in (('force', lambda k: 1000 * float(F[k]['f_err_mae'])), ('barrier', lambda k: max(B[k], 0.1))):
        KK = [k for k in K if q == 'force' or k in B]
        x = np.array([nf[k] for k in KK])
        b = np.array([bs(k) for k in KK], float)
        y = np.array([get(k) for k in KK])
        boot = []
        for _ in range(3000):
            i = rng.integers(0, len(y), len(y))
            if b[i].min() == b[i].max():
                continue
            boot.append(fit(x[i], b[i], y[i]))
        used, pr = set(), []
        for k in sorted([k for k in KK if not bs(k)], key=lambda k: nf[k]):
            c = [j for j in KK if bs(j) and j not in used and abs(nf[j] - nf[k]) <= 0.05]
            if c:
                j = min(c, key=lambda j: abs(nf[j] - nf[k]))
                used.add(j)
                pr.append(np.log(get(j) / get(k)))
        pr = np.array(pr)
        pb = [np.exp(np.median(rng.choice(pr, len(pr)))) for _ in range(3000)]
        out.append(dict(model=m, quantity=q, n_bs=int(b.sum()), n_cs=int(len(b) - b.sum()),
                        nfod_bs=round(float(np.median(x[b == 1])), 2), nfod_cs=round(float(np.median(x[b == 0])), 2),
                        reg_factor=round(float(fit(x, b, y)), 2), reg_lo=round(float(np.percentile(boot, 2.5)), 2),
                        reg_hi=round(float(np.percentile(boot, 97.5)), 2), n_pairs=len(pr),
                        pair_ratio=round(float(np.exp(np.median(pr))), 2), pair_lo=round(float(np.percentile(pb, 2.5)), 2),
                        pair_hi=round(float(np.percentile(pb, 97.5)), 2)))
with open(f'{RES}/bs_vs_cs_matched.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for r in out:
    print(r)

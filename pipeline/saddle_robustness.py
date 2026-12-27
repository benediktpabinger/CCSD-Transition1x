"""Do the factors at the located transition states depend on the structures that are not first-order saddles?

Same definitions as pipeline/model_ts_summary.py (low: closed-shell and N_FOD < 0.2, high: N_FOD >= 1,
ratio = median(high) / median(low), 95 % bootstrap CI with 5000 resamples), on three subsets of the located
transition states, by the class of the saddle check in results/search_outcomes.csv:

  all        every located transition state with a DFT force (the paper numbers)
  saddle     first-order saddle points of the model (route, one_end, same_end, elsewhere)
  intended   first-order saddle points that connect the intended reactant and product (route)

Output results/saddle_robustness.csv

    python pipeline/saddle_robustness.py
"""
import csv
import os

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
M = ('esen', 'uma-s', 'uma-m', 'mace-omol')
SUB = (('all', None), ('saddle', ('route', 'one_end', 'same_end', 'elsewhere')), ('intended', ('route',)))

nf = {(r['model'], r['rxn']): float(r['nfod_model_ts']) for r in csv.DictReader(open(f'{RES}/fod_model_ts.csv'))}
F = {(r['model'], r['rxn']): r for r in csv.DictReader(open(f'{RES}/d37_forces.csv'))}
B = {(r['model'], r['rxn']): float(r['error_mev']) for r in csv.DictReader(open(f'{RES}/d40_barriers.csv'))}
C = {(r['model'], r['rxn']): r['cls'] for r in csv.DictReader(open(f'{RES}/search_outcomes.csv'))}


def bs(k):
    return abs(float(F[k]['s2'])) > 0.05


def force(S):
    return [1000 * float(F[k]['f_err_mae']) for k in S]


def barrier(S):
    return [abs(B[k]) for k in S if k in B]


def ratio(a, b, rng, n=5000):
    a, b = np.array(a), np.array(b)
    r = [np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) for _ in range(n)]
    return np.median(a) / np.median(b), np.percentile(r, 2.5), np.percentile(r, 97.5)


rows = []
for name, classes in SUB:
    rng = np.random.default_rng(0)
    for m in M:
        K = [k for k in F if k[0] == m and (classes is None or C[k] in classes)]
        lo = [k for k in K if nf[k] < 0.2 and not bs(k)]
        hi = [k for k in K if nf[k] >= 1]
        for q, fn in (('force', force), ('barrier', barrier)):
            r, a, b = ratio(fn(hi), fn(lo), rng)
            rows.append(dict(subset=name, model=m, quantity=q, n_low=len(fn(lo)), n_high=len(fn(hi)),
                             median_low=round(float(np.median(fn(lo))), 2),
                             median_high=round(float(np.median(fn(hi))), 2),
                             ratio=round(r, 2), ratio_lo=round(a, 2), ratio_hi=round(b, 2)))
with open(f'{RES}/saddle_robustness.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(*r.values(), sep='\t')

"""Robustness of the paper numbers to the 40 reactions whose OMol25 label is on a higher SCF solution (D46).

The 40 are the rows of results/label_all.csv with status ok and d_e_mev < -1. Low and high groups, force and
barrier error, ratio and bootstrap as in pipeline/training_point_summary.py and pipeline/model_ts_summary.py:
  low   closed-shell, N_FOD < 0.2              high   N_FOD >= 1 (either class)
  ratio = median(high) / median(low), 95 % bootstrap CI (5000 resamples, seed 0)

  where = t1x_ts      model vs OMol25 label at the Transition1x TS (results/model_sp_ts_all.csv), force only
  where = located_ts  model vs our DFT at the located TS (results/d37_forces.csv, results/d40_barriers.csv)
  set   = all         every structure, as in the text
  set   = without40   without the structures of the 40 reactions
  n_removed_low/high  structures of the 40 reactions in the low / high group

Output results/label_robustness.csv

    python pipeline/label_robustness.py
"""
import csv
import os

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
M = ('esen', 'uma-s', 'uma-m', 'mace-omol')

L = [r for r in csv.DictReader(open(f'{RES}/label_all.csv')) if r['status'] == 'ok']
ours = {r['rxn']: r['class_ours'] for r in L}
bad = {r['rxn'] for r in L if float(r['d_e_mev']) < -1}
assert len(bad) == 40

T = [r for r in csv.DictReader(open(f'{RES}/model_sp_ts_all.csv')) if r['f_mae']]
nf = {(r['model'], r['rxn']): float(r['nfod_model_ts']) for r in csv.DictReader(open(f'{RES}/fod_model_ts.csv'))}
F = {(r['model'], r['rxn']): r for r in csv.DictReader(open(f'{RES}/d37_forces.csv'))}
B = {(r['model'], r['rxn']): float(r['error_mev']) for r in csv.DictReader(open(f'{RES}/d40_barriers.csv'))}


def ratio(a, b, rng, n=5000):
    a, b = np.array(a), np.array(b)
    r = [np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) for _ in range(n)]
    return np.median(a) / np.median(b), np.percentile(r, 2.5), np.percentile(r, 97.5)


def groups(m, where):
    """(rxn, force error, |barrier error| or None) of the low and the high group."""
    if where == 't1x_ts':
        R = [r for r in T if r['model'] == m]
        lo = [(r['rxn'], 1000 * float(r['f_mae']), None) for r in R
              if float(r['nfod']) < 0.2 and ours.get(r['rxn']) == 'cs']
        hi = [(r['rxn'], 1000 * float(r['f_mae']), None) for r in R if float(r['nfod']) >= 1]
    else:
        K = [k for k in F if k[0] == m]
        v = lambda k: (k[1], 1000 * float(F[k]['f_err_mae']), abs(B[k]) if k in B else None)
        lo = [v(k) for k in K if nf[k] < 0.2 and abs(float(F[k]['s2'])) <= 0.05]
        hi = [v(k) for k in K if nf[k] >= 1]
    return lo, hi


rows = []
for where in ('t1x_ts', 'located_ts'):
    for m in M:
        lo, hi = groups(m, where)
        for q, i in (('force', 1), ('barrier', 2)):
            if where == 't1x_ts' and q == 'barrier':
                continue
            for s in ('all', 'without40'):
                rng = np.random.default_rng(0)
                a = [x[i] for x in lo if x[i] is not None and (s == 'all' or x[0] not in bad)]
                b = [x[i] for x in hi if x[i] is not None and (s == 'all' or x[0] not in bad)]
                r, r0, r1 = ratio(b, a, rng)
                rows.append(dict(where=where, model=m, quantity=q, set=s, n_low=len(a), n_high=len(b),
                                 n_removed_low=sum(x[0] in bad for x in lo if x[i] is not None),
                                 n_removed_high=sum(x[0] in bad for x in hi if x[i] is not None),
                                 median_low=round(float(np.median(a)), 2), median_high=round(float(np.median(b)), 2),
                                 ratio=round(r, 2), ratio_lo=round(r0, 2), ratio_hi=round(r1, 2),
                                 share_43_high=round(100 * np.mean(np.array(b) > 43), 1) if q == 'barrier' else ''))
with open(f'{RES}/label_robustness.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(*r.values())

"""Paper 3.1: force error at the 10,009 Transition1x transition states, all in the OMol25 training data (D03, D08).

Per model, from results/model_sp_ts_all.csv (model vs OMol25 label at the stored TS). Its split column is the
Transition1x split, which carries no held-out meaning for the OMol25 models, so all rows are used:
  low   closed-shell, N_FOD < 0.2              high   N_FOD >= 1 (either class)
  force error = f_mae (meV/A); ratio = median(high) / median(low), 95 % bootstrap CI (5000, seed 0)
Spin class is ours, from the D46 label check (results/label_all.csv, class_ours). The 16 TS where our run failed
have no class and are left out of the low group (5 of them have N_FOD < 0.2; none has N_FOD >= 1).


Per N_FOD range (< 0.2, 0.2-0.5, 0.5-1, >= 1; paper Table of 3.1), either class: n_ts, n_checked (our run finished),
n_lower (our SCF solution more than 1 meV below the OMol25 label) and the median force error of each model over all
TS in the range.

Broken-symmetry against closed-shell at the same N_FOD (paper 3.1, second paragraph): every broken-symmetry TS with
0.4 <= N_FOD < 0.9 (class ours) is paired with the closed-shell TS of nearest N_FOD, at most 0.02 away, each
closed-shell TS used once (0.02 keeps the median N_FOD of the two sides equal; with 0.05 they differ by 0.03; broken-symmetry TS taken from high to low N_FOD,
those without a partner are left out). bs_cs = median(BS) / median(CS) over the pairs, 95 % bootstrap CI over pairs.

Output results/training_point_summary.csv, results/training_point_ranges.csv, results/training_point_bscs.csv

    python pipeline/training_point_summary.py
"""
import csv
import os

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
rows = [r for r in csv.DictReader(open(f'{RES}/model_sp_ts_all.csv')) if r['f_mae']]
ours = {r['rxn']: r['class_ours'] for r in csv.DictReader(open(f'{RES}/label_all.csv')) if r['status'] == 'ok'}
rng = np.random.default_rng(0)


def ratio(a, b, n=5000):
    a, b = np.array(a), np.array(b)
    r = [np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) for _ in range(n)]
    return np.median(a) / np.median(b), np.percentile(r, 2.5), np.percentile(r, 97.5)


out = []
for m in ('esen', 'uma-s', 'uma-m', 'mace-omol'):
    R = [r for r in rows if r['model'] == m]
    lo = [1000 * float(r['f_mae']) for r in R if float(r['nfod']) < 0.2 and ours.get(r['rxn']) == 'cs']
    hi = [1000 * float(r['f_mae']) for r in R if float(r['nfod']) >= 1]
    q, a, b = ratio(hi, lo)
    out.append(dict(model=m, n_low=len(lo), n_high=len(hi), median_low=round(float(np.median(lo)), 2),
                    median_high=round(float(np.median(hi)), 2), ratio=round(q, 2), ratio_lo=round(a, 2), ratio_hi=round(b, 2)))
with open(f'{RES}/training_point_summary.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for r in out:
    print(r)

lab = {r['rxn']: r for r in csv.DictReader(open(f'{RES}/label_all.csv'))}
out = []
for name, a, b in (('<0.2', 0, 0.2), ('0.2-0.5', 0.2, 0.5), ('0.5-1', 0.5, 1), ('>=1', 1, np.inf), ('all', 0, np.inf)):
    R = [r for r in rows if a <= float(r['nfod']) < b]
    ok = [x for x in {r['rxn'] for r in R} if lab[x]['status'] == 'ok']
    low = [x for x in ok if float(lab[x]['d_e_mev']) < -1]
    d = dict(nfod=name, n_ts=len({r['rxn'] for r in R}), n_checked=len(ok), n_lower=len(low),
             share_lower=round(100 * len(low) / len(ok), 2))
    for m in ('esen', 'uma-s', 'uma-m', 'mace-omol'):
        d[f'median_{m}'] = round(float(np.median([1000 * float(r['f_mae']) for r in R if r['model'] == m])), 2)
    out.append(d)
with open(f'{RES}/training_point_ranges.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for r in out:
    print(*r.values())

out = []
for m in ('esen', 'uma-s', 'uma-m', 'mace-omol'):
    R = [(float(r['nfod']), 1000 * float(r['f_mae']), ours[r['rxn']]) for r in rows if r['model'] == m and r['rxn'] in ours]
    bs = sorted([(x, f) for x, f, c in R if c == 'bs' and 0.4 <= x < 0.9], reverse=True)
    cs = np.array(sorted((x, f) for x, f, c in R if c == 'cs'))
    used = np.zeros(len(cs), bool)
    P = []
    for x, f in bs:
        free = np.where(~used & (np.abs(cs[:, 0] - x) <= 0.02))[0]
        if len(free):
            j = free[np.argmin(np.abs(cs[free, 0] - x))]
            used[j] = True
            P.append((x, f, cs[j, 0], cs[j, 1]))
    P = np.array(P)
    boot = []
    for _ in range(5000):
        k = rng.integers(0, len(P), len(P))
        boot.append(np.median(P[k, 1]) / np.median(P[k, 3]))
    out.append(dict(model=m, n_bs=len(bs), n_pairs=len(P), nfod_bs=round(float(np.median(P[:, 0])), 2),
                    nfod_cs=round(float(np.median(P[:, 2])), 2), median_bs=round(float(np.median(P[:, 1])), 2),
                    median_cs=round(float(np.median(P[:, 3])), 2),
                    bs_cs=round(float(np.median(P[:, 1]) / np.median(P[:, 3])), 2),
                    bs_cs_lo=round(float(np.percentile(boot, 2.5)), 2), bs_cs_hi=round(float(np.percentile(boot, 97.5)), 2),
                    max_dnfod=round(float(np.abs(P[:, 0] - P[:, 2]).max()), 3)))
with open(f'{RES}/training_point_bscs.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for r in out:
    print(r)

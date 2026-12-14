"""Three checks the paper cites as "(SI)" (Results 3.2, Discussion "Possible causes"; SI Section S6).

1. Same reactions at both structures. For each model, the reactions of its located low group (closed-shell,
   N_FOD < 0.2 at the located TS) and high group (N_FOD >= 1 at the located TS), as in model_ts_summary.py.
   For exactly these reactions, the force error of the model at the Transition1x TS against the OMol25 label
   (results/model_sp_ts_all.csv): ratio = median(high) / median(low), 95 % bootstrap CI (5000, seed 0).
2. <S^2> of the DFT solution at the located TS by N_FOD range, pooled over the four models
   (results/d37_forces.csv, N_FOD from results/fod_model_ts.csv): n, 5th/50th/95th percentile of |<S^2>|, and the
   share with 0.05 < <S^2> < 0.9 (partly broken).
3. Force agreement of our protocol with the OMol25 labels by N_FOD range, at the Transition1x TS where both are on
   the same SCF solution (results/label_all.csv, status ok and |d_e_mev| <= 1): median and 95th percentile of the
   mean absolute difference of the force components (f_mae, eV/A -> meV/A).

Output results/discussion_checks.csv (check, row, key, value)

    python pipeline/discussion_checks.py
"""
import csv
import os

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
M = ('esen', 'uma-s', 'uma-m', 'mace-omol')
rng = np.random.default_rng(0)
out = []


def put(check, row, **kv):
    for k, v in kv.items():
        out.append(dict(check=check, row=row, key=k, value=v))


def ratio(a, b, n=5000):
    a, b = np.array(a), np.array(b)
    r = [np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) for _ in range(n)]
    return np.median(a) / np.median(b), np.percentile(r, 2.5), np.percentile(r, 97.5)


nf = {(r['model'], r['rxn']): float(r['nfod_model_ts']) for r in csv.DictReader(open(f'{RES}/fod_model_ts.csv'))}
F = {(r['model'], r['rxn']): r for r in csv.DictReader(open(f'{RES}/d37_forces.csv'))}
T = {(r['model'], r['rxn']): 1000 * float(r['f_mae']) for r in csv.DictReader(open(f'{RES}/model_sp_ts_all.csv'))
     if r['f_mae']}

# 1. same reactions at both structures
for m in M:
    K = [k for k in F if k[0] == m]
    lo = [k for k in K if nf[k] < 0.2 and abs(float(F[k]['s2'])) <= 0.05]
    hi = [k for k in K if nf[k] >= 1]
    q, a, b = ratio([1000 * float(F[k]['f_err_mae']) for k in hi], [1000 * float(F[k]['f_err_mae']) for k in lo])
    tlo, thi = [T[k] for k in lo if k in T], [T[k] for k in hi if k in T]
    tq, ta, tb = ratio(thi, tlo)
    put('same_reactions', m, n_low=len(tlo), n_high=len(thi), located_ratio=round(q, 2),
        t1x_median_low=round(float(np.median(tlo)), 2), t1x_median_high=round(float(np.median(thi)), 2),
        t1x_ratio=round(tq, 2), t1x_ratio_lo=round(ta, 2), t1x_ratio_hi=round(tb, 2))

# 2. <S^2> at the located TS by N_FOD range
for name, a, b in (('<0.5', 0, 0.5), ('0.5-1.0', 0.5, 1.0), ('1.0-1.2', 1.0, 1.2), ('>=1.2', 1.2, 99)):
    s = np.array([abs(float(F[k]['s2'])) for k in F if a <= nf[k] < b])
    put('s2_located', name, n=len(s), s2_p05=round(float(np.percentile(s, 5)), 2),
        s2_median=round(float(np.median(s)), 2), s2_p95=round(float(np.percentile(s, 95)), 2),
        share_closed=round(100 * float(np.mean(s <= 0.05)), 0),
        share_partly=round(100 * float(np.mean((s > 0.05) & (s < 0.9))), 0),
        share_full=round(100 * float(np.mean(s >= 0.9)), 0))

# 3. force agreement with the OMol25 labels on the same SCF solution
fod = {r['rxn']: float(r['nfod']) for r in csv.DictReader(open(f'{RES}/fod_ts_all.csv')) if r['nfod']}
L = [(fod[r['rxn']], 1000 * float(r['f_mae'])) for r in csv.DictReader(open(f'{RES}/label_all.csv'))
     if r['status'] == 'ok' and abs(float(r['d_e_mev'])) <= 1 and r['rxn'] in fod]
for name, a, b in (('<0.2', 0, 0.2), ('0.2-0.5', 0.2, 0.5), ('0.5-1', 0.5, 1.0), ('>=1', 1.0, 99)):
    f = np.array([x for n, x in L if a <= n < b])
    put('force_agreement', name, n=len(f), median_mev_a=round(float(np.median(f)), 2),
        p95_mev_a=round(float(np.percentile(f, 95)), 2))

with open(f'{RES}/discussion_checks.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['check', 'row', 'key', 'value'])
    w.writeheader()
    w.writerows(out)
for c in ('same_reactions', 's2_located', 'force_agreement'):
    rows = sorted({o['row'] for o in out if o['check'] == c}, key=[o['row'] for o in out].index)
    for r in rows:
        print(c, r, {o['key']: o['value'] for o in out if o['check'] == c and o['row'] == r})

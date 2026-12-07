"""Paper, not in the text yet: is the force error at the located TS explained by distance from the training data?

Per located TS with a DFT force comparison: Kabsch RMSD (A, all atoms, same atom order) to the Transition1x TS
(d_ts) and to the nearest structure of the Transition1x path of the same reaction (d_path). All Transition1x
structures are in the OMol25 training data. Then, per model, Spearman rank correlations of the force error
with N_FOD and with each distance, and the partial ones (ranks, the other variable regressed out).

The distances need data/Transition1x.h5 (6.5 GB): run that step in a SLURM job, as the login node limits CPU
time. If results/distance_from_training.csv exists, only the statistics are computed.

Input   results/fod_model_ts.csv, d37_forces.csv; ~/neb_fsm/fsm/<model>/<rxn>/transition_state.xyz
Output  results/distance_from_training.csv, results/distance_from_training_summary.csv

    python pipeline/distance_from_training.py
"""
import csv
import os

import numpy as np

H = os.path.expanduser('~')
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
OUT = f'{RES}/distance_from_training.csv'


def kabsch_rmsd(P, Q):                 # P (k, n, 3), Q (n, 3)
    Pc = P - P.mean(1, keepdims=True)
    Qc = Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(np.einsum('kni,nj->kij', Pc, Qc))
    S[:, -1] *= np.sign(np.linalg.det(np.einsum('kij,kjl->kil', U, Vt)))
    return np.sqrt(np.maximum((Pc ** 2).sum((1, 2)) + (Qc ** 2).sum() - 2 * S.sum(1), 0) / Q.shape[0])


def distances():
    import h5py
    from ase.io import read
    D = {(r['model'], r['rxn']): r for r in csv.DictReader(open(f'{RES}/d37_forces.csv'))}
    nfl = {(r['model'], r['rxn']): float(r['nfod_model_ts']) for r in csv.DictReader(open(f'{RES}/fod_model_ts.csv'))}
    need, path = {k[1] for k in D}, {}
    with h5py.File(os.environ.get('T1X_H5', f'{H}/data/Transition1x.h5'), 'r') as f:
        for sp in ('train', 'val', 'test'):
            for g in f[sp].values():
                for rx, h in g.items():
                    if rx in need and rx not in path:
                        path[rx] = (h['positions'][()], h['transition_state']['positions'][()][0])
    out = []
    for (m, rx), r in D.items():
        p = f'{H}/neb_fsm/fsm/{m}/{rx}/transition_state.xyz'
        if rx not in path or not os.path.exists(p) or (m, rx) not in nfl:
            continue
        x = read(p).positions
        frames, ts = path[rx]
        out.append(dict(model=m, rxn=rx, group=r['group'], nfod=nfl[m, rx], err=1000 * float(r['f_err_mae']),
                        d_ts=float(kabsch_rmsd(ts[None], x)[0]), d_path=float(kabsch_rmsd(frames, x).min())))
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


def rank(a):
    r = np.empty(len(a))
    o = np.argsort(a, kind='stable')
    a = np.asarray(a)[o]
    i = 0
    while i < len(a):                   # average ranks for ties
        j = i
        while j + 1 < len(a) and a[j + 1] == a[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def partial(x, y, z):                   # Spearman of x and y with z regressed out of both
    x, y, z = rank(x), rank(y), rank(z)
    res = lambda a: a - np.polyval(np.polyfit(z, a, 1), z)
    return np.corrcoef(res(x), res(y))[0, 1]


if not os.path.exists(OUT):
    distances()
rows = list(csv.DictReader(open(OUT)))
summ = []
for m in ('esen', 'uma-s', 'uma-m', 'mace-omol'):
    R = [r for r in rows if r['model'] == m]
    e, n = [float(r['err']) for r in R], [float(r['nfod']) for r in R]
    s = dict(model=m, n=len(R), rho_err_nfod=round(np.corrcoef(rank(e), rank(n))[0, 1], 2))
    for d in ('d_ts', 'd_path'):
        x = [float(r[d]) for r in R]
        s[f'median_{d}'] = round(float(np.median(x)), 3)
        s[f'rho_err_{d}'] = round(np.corrcoef(rank(e), rank(x))[0, 1], 2)
        s[f'partial_err_{d}_given_nfod'] = round(partial(e, x, n), 2)
        s[f'partial_err_nfod_given_{d}'] = round(partial(e, n, x), 2)
    summ.append(s)
    print(s)
with open(f'{RES}/distance_from_training_summary.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0]))
    w.writeheader()
    w.writerows(summ)

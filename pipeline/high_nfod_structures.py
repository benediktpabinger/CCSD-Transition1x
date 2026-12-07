"""Paper, not in the text yet: what the located transition states at high N_FOD are.

Per located TS with a DFT force comparison: N_FOD at the located TS and at the Transition1x TS, force error,
number of fragments in the bond graph (bonded below 1.25 x sum of covalent radii), the shortest distance
between fragments, the class of the saddle check (check_v2) and <S^2>. Prints, per N_FOD range, the median
force error, the share of fragmented structures, the check classes and the share of broken-symmetry.

Input   results/fod_model_ts.csv, d37_forces.csv, model_sp_ts_all.csv;
        ~/neb_fsm/fsm/<model>/<rxn>/transition_state.xyz, ~/neb_fsm/check_v2/<model>/<rxn>_fsm.json
Output  results/high_nfod_structures.csv

    python pipeline/high_nfod_structures.py
"""
import collections
import csv
import json
import os

import numpy as np
from ase.data import covalent_radii
from ase.io import read

H = os.path.expanduser('~')
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
nfl = {(r['model'], r['rxn']): float(r['nfod_model_ts']) for r in csv.DictReader(open(f'{RES}/fod_model_ts.csv'))}
nft = {r['rxn']: float(r['nfod']) for r in csv.DictReader(open(f'{RES}/model_sp_ts_all.csv')) if r['model'] == 'esen'}
D = {(r['model'], r['rxn']): r for r in csv.DictReader(open(f'{RES}/d37_forces.csv'))}


def graph(a, f=1.25):
    d = a.get_all_distances()
    r = covalent_radii[a.numbers]
    return (d < f * (r[:, None] + r[None, :])) & ~np.eye(len(a), dtype=bool), d


def frags(adj):
    seen = -np.ones(len(adj), int)
    c = 0
    for i in range(len(adj)):
        if seen[i] >= 0:
            continue
        st = [i]
        seen[i] = c
        while st:
            j = st.pop()
            for k in np.where(adj[j])[0]:
                if seen[k] < 0:
                    seen[k] = c
                    st.append(k)
        c += 1
    return c, seen


out = []
for (m, rx), r in D.items():
    p = f'{H}/neb_fsm/fsm/{m}/{rx}/transition_state.xyz'
    if (m, rx) not in nfl or not os.path.exists(p):
        continue
    a = read(p)
    adj, d = graph(a)
    n, lab = frags(adj)
    gap = min(d[i, j] for i in range(len(a)) for j in range(len(a)) if lab[i] != lab[j]) if n > 1 else 0.0
    cj = f'{H}/neb_fsm/check_v2/{m}/{rx}_fsm.json'
    cls = json.load(open(cj)).get('cls', '?') if os.path.exists(cj) else '?'
    out.append(dict(model=m, rxn=rx, group=r['group'], nfod_model_ts=nfl[m, rx], nfod_t1x_ts=nft.get(rx, ''),
                    f_err_mev=round(1000 * float(r['f_err_mae']), 2), n_fragments=n, fragment_gap=round(float(gap), 3),
                    check=cls, s2=float(r['s2'])))
with open(f'{RES}/high_nfod_structures.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)

for b0, b1 in ((0, 0.2), (0.8, 1.0), (1.0, 1.2), (1.2, 1.4), (1.4, 9)):
    S = [o for o in out if b0 <= o['nfod_model_ts'] < b1]
    print(f"N_FOD {b0}-{b1}: n {len(S)}, force error {np.median([o['f_err_mev'] for o in S]):.1f}, "
          f"fragmented {np.mean([o['n_fragments'] > 1 for o in S]) * 100:.0f} %, "
          f"BS {np.mean([abs(o['s2']) > 0.05 for o in S]) * 100:.0f} %, "
          f"check {dict(collections.Counter(o['check'] for o in S).most_common(5))}")
for b0, b1 in ((1.0, 1.2), (1.4, 9)):
    for f in (False, True):
        T = [o for o in out if b0 <= o['nfod_model_ts'] < b1 and (o['n_fragments'] > 1) == f]
        if T:
            print(f"  N_FOD {b0}-{b1}, {'fragmented' if f else 'one piece'}: n {len(T)}, "
                  f"force error {np.median([o['f_err_mev'] for o in T]):.1f}")
print('results/high_nfod_structures.csv')

"""Two small tables behind SI Section S1, read from ORCA outputs on the cluster.

1. The 16 label-check calculations that did not finish (results/label_all.csv, status != ok), from
   ~/orca6_label_all/<rxn>/uks_sp.out:
     stab_diverged   the iterative solver of the stability analysis did not converge
     restart_same    the stability analysis found a negative eigenvalue, the restarted SCF returned, ORCA aborted
     scf_failed      the first SCF did not converge
   with the lowest eigenvalue printed (E_h) and N_FOD of the transition state.
2. The test of ORCA 6.0.0 (D16), archived in ~/orca600_hinge_t1x/<rxn>/uks_sp.out:
     aborted (stability analysis unstable, ORCA aborted), normal (terminated normally), unfinished (neither)

Output results/orca_failures.csv (set, rxn, outcome, eigenvalue, nfod)

    python pipeline/orca_failures.py
"""
import csv
import glob
import os
import re

H = os.path.expanduser('~')
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
fod = {r['rxn']: r['nfod'] for r in csv.DictReader(open(f'{RES}/fod_ts_all.csv'))}
rows = []
for r in csv.DictReader(open(f'{RES}/label_all.csv')):
    if r['status'] == 'ok':
        continue
    t = open(f"{H}/orca6_label_all/{r['rxn']}/uks_sp.out", errors='ignore').read()
    lam = re.findall(r'E\(\s*0\)\s*=\s*(-?[0-9.]+)', t)
    if 'SCF NOT CONVERGED' in t:
        kind, lam = 'scf_failed', []
    elif 'did not converge' in t:
        kind, lam = 'stab_diverged', []
    else:
        kind = 'restart_same'
    rows.append(dict(set='label_all', rxn=r['rxn'], outcome=kind, eigenvalue=lam[0] if lam else '', nfod=fod[r['rxn']]))
for f in sorted(glob.glob(f'{H}/orca600_hinge_t1x/rxn*/uks_sp.out')):
    t = open(f, errors='ignore').read()
    kind = 'normal' if 'TERMINATED NORMALLY' in t else ('aborted' if 'aborting' in t.lower() else 'unfinished')
    rx = f.split('/')[-2]
    rows.append(dict(set='orca600', rxn=rx, outcome=kind, eigenvalue='', nfod=fod.get(rx, '')))
with open(f'{RES}/orca_failures.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for s in ('label_all', 'orca600'):
    c = {}
    for r in rows:
        if r['set'] == s:
            c[r['outcome']] = c.get(r['outcome'], 0) + 1
    print(s, c)

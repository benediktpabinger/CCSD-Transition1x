"""One row per transition-state search of the paper (510 reactions, four models): outcome and class of the result.

Input   ~/neb_fsm/fsm/<model>/<rxn>/result.json   status of the freezing-string search and the Sella refinement
        ~/neb_fsm/check_v2/<model>/<rxn>_fsm.json  class of the converged structure (D23 check with the D35 fixes):
            route (intended), one_end (intermediate), same_end, elsewhere (other reaction), no_mode (not a saddle),
            multi (higher-order saddle), unconverged (unresolved)
        results/d24_set.csv, d29_set.csv           the 510 reactions and their groups
Output  results/search_outcomes.csv (model, rxn, group, status, converged, cls, error)
        Basis of SI Section S4 (failures, Table S4); results/search_checks.csv holds the same counts per model and group.

    python pipeline/search_outcomes.py
"""
import csv
import glob
import json
import os

H = os.path.expanduser('~')
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(REPO, 'results')
S = {r['rxn']: r for n in ('d24_set', 'd29_set') for r in csv.DictReader(open(f'{RES}/{n}.csv'))}
rows = []
for m in ('esen', 'uma-s', 'uma-m', 'mace-omol'):
    cls = {}
    for f in glob.glob(f'{H}/neb_fsm/check_v2/{m}/*_fsm.json'):
        j = json.load(open(f))
        cls[j['rxn']] = j['cls']
    for f in sorted(glob.glob(f'{H}/neb_fsm/fsm/{m}/*/result.json')):
        j = json.load(open(f))
        if j['rxn'] in S:
            conv = bool(j.get('criterion_met'))
            rows.append(dict(model=m, rxn=j['rxn'], group=S[j['rxn']]['group'], status=j.get('status', ''), converged=int(conv),
                             cls=cls.get(j['rxn'], '') if conv else '', error=str(j.get('error', ''))[:80].replace('\n', ' ')))
with open(f'{RES}/search_outcomes.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), 'searches')

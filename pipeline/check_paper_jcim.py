"""Check the numbers of the JCIM manuscript (docs/paper_jcim) against the results files.

Covers the abstract, the counts in Methods, Results 3.1-3.5, the Discussion and Conclusion ranges, main-text Tables 1 to 3
and the Supporting Information (Sections S1, S2, S4, S6, Tables S1, S2, S4-S10). Not covered: the settings of the search
(SI Section S3, Table S3) and of MACE-T1x, which are settings and not results.
Exits with 1 and lists every number that is missing from the text.

    python pipeline/check_paper_jcim.py        (from the repository root)
"""
import csv
import sys

R = 'results/'
D = 'docs/paper_jcim/'
M = ('esen', 'uma-s', 'uma-m', 'mace-omol')
NAME = {'esen': 'eSEN', 'uma-s': 'UMA-S', 'uma-m': 'UMA-M', 'mace-omol': 'MACE-OMol'}
bad = []


def text(*names):
    return ' '.join(' '.join(open(D + n, encoding='utf-8').read().split()) for n in names)


def want(txt, s, why):
    if ' '.join(s.split()) not in txt:
        bad.append('%s: missing %r' % (why, s))


def rows(name):
    return list(csv.DictReader(open(R + name)))


def rng(v, fmt='%.0f', sep='--'):
    return fmt % min(v) + sep + fmt % max(v)


def th(n):
    return '{:,}'.format(int(n)).replace(',', '{,}')


res, dis, con, abst, intro, si = (text(n) for n in ('results.tex', 'discussion.tex', 'conclusion.tex', 'abstract.tex',
                                                     'introduction.tex', 'si.tex'))
tp = {r['model']: r for r in rows('training_point_summary.csv')}
bc = {r['model']: r for r in rows('training_point_bscs.csv')}
ms = {(r['model'], r['quantity']): r for r in rows('model_ts_summary.csv')}

# --- Results 3.1-3.3, ranges


def pct(m):
    """Share above 43 meV at N_FOD >= 1 in whole per cent, from the count (the file rounds to 0.1 %)."""
    r = ms[(m, 'barrier')]
    n = int(r['n_high'])
    return int(100 * round(float(r['share_43_high']) * n / 100) / n + 0.5)


f = lambda d, k: [float(d[m][k]) for m in M]
g = lambda q, k: [float(ms[(m, q)][k]) for m in M]
want(res, 'the median force error is %s\\,meV/\\AA{}. It rises steadily' % rng(f(tp, 'median_low')), '3.1 low')
want(res, 'is %s\\,meV/\\AA{}, %s times' % (rng(f(tp, 'median_high')), rng(f(tp, 'ratio'), '%.1f', ' to ')), '3.1 high')
want(res, 'This gives %s pairs' % bc['esen']['n_pairs'], '3.1 pairs')
want(res, 'is %s times that of their closed-shell partners' % rng(f(bc, 'bs_cs'), '%.2f', ' to '), '3.1 BS/CS')
want(res, 'the median force error is %s\\,meV/\\AA{}. It rises with' % rng(g('force', 'median_low')), '3.2 low')
want(res, 'is %s\\,meV/\\AA{}, %s times' % (rng(g('force', 'median_high')), rng(g('force', 'ratio'), '%.1f', ' to ')), '3.2 high')
want(res, 'Their median is %s times' % rng(g('force', 'bs_cs'), '%.1f', ' to '), '3.2 BS/CS')
want(res, 'against %s times at the Transition1x' % rng(f(bc, 'bs_cs'), '%.2f', ' to '), '3.2 BS/CS T1x')
want(res, 'the median barrier error is %s\\,meV, well below' % rng(g('barrier', 'median_low')), '3.3 low')
want(res, 'is %s\\,meV, %s times' % (rng(g('barrier', 'median_high')), rng(g('barrier', 'ratio'), '%.1f', ' to ')), '3.3 high')
for m in M:
    want(res, '%d\\,\\%% (%s)' % (pct(m), NAME[m]), '3.3 share ' + m)
want(res, 'with a median %.1f and %.1f times' % (float(ms[('esen', 'barrier')]['bs_cs']), float(ms[('uma-s', 'barrier')]['bs_cs'])),
     '3.3 BS/CS')

# --- Table 2
for m in M:
    t, b = tp[m], bc[m]
    want(res, '%s & %.1f & %s & %.1f & %.1f & %.2f [%.2f--%.2f] & %.2f/%.2f' % (
        th(t['n_low']), float(t['median_low']), t['n_high'], float(t['median_high']), float(t['ratio']),
        float(b['bs_cs']), float(b['bs_cs_lo']), float(b['bs_cs_hi']), float(b['nfod_bs']), float(b['nfod_cs'])),
        'Table 2 T1x ' + m)
    for q in ('force', 'barrier'):
        r = ms[(m, q)]
        want(res, '%s & %.1f & %s & %.1f & %.1f & %.2f [%.2f--%.2f]' % (
            r['n_low'], float(r['median_low']), r['n_high'], float(r['median_high']), float(r['ratio']),
            float(r['bs_cs']), float(r['bs_cs_lo']), float(r['bs_cs_hi'])), 'Table 2 %s %s' % (q, m))

# --- Results 3.4, Table 3
for r in rows('training_point_ranges.csv'):
    if int(r['n_lower']):
        want(res, '%s & %s (' % (th(r['n_checked']), r['n_lower']), 'Table 3 ' + r['nfod'])
lr = [r for r in rows('label_robustness.csv') if r['where'] == 't1x_ts' and r['set'] == 'without40']
want(res, 'falls only from %s to %s' % (rng(f(tp, 'ratio'), '%.1f'), rng([float(r['ratio']) for r in lr], '%.1f')), '3.4 without 40')

# --- Results 3.5 control model
cc = {r['quantity']: r for r in rows('cause_checks.csv') if r['check'] == 'mace-t1x'}
want(res, 'rises from %.1f\\,meV/\\AA{}' % float(cc['median_low']['value']), '3.5 low')
want(res, 'to %.1f\\,meV/\\AA{} at' % float(cc['median_high']['value']), '3.5 high')
want(res, 'a factor of %.1f (95\\,\\%% interval %.1f--%.1f)' % tuple(float(cc['ratio_high_low'][k]) for k in ('value', 'lo', 'hi')), '3.5 ratio')

# --- the same ranges elsewhere
r_f, r_b = rng(g('force', 'ratio'), '%.1f', ' to '), rng(g('barrier', 'ratio'), '%.1f', ' to ')
for name, t in (('abstract', abst), ('conclusion', con)):
    want(t, 'rises %s times' % r_f, name + ' force factor')
    want(t, 'barrier error %s times' % r_b, name + ' barrier factor')
want(dis, 'which rise %s times' % r_f, 'discussion force factor')
want(dis, '(%s\\,meV)' % rng(g('barrier', 'median_high')), 'discussion barrier medians')
share = [pct(m) for m in M]
want(dis, '%s\\,\\%% of their barriers' % rng(share, '%.0f', ' to '), 'discussion share')
hi = next(r for r in rows('training_point_ranges.csv') if r['nfod'] == '>=1')
for name, t in (('abstract', abst), ('introduction', intro)):
    want(t, '%.0f\\,\\%% of' % float(hi['share_lower']), name + ' share of labels')

# --- discussion_checks.csv: main text and SI Tables S7-S9
dc = {}
for r in rows('discussion_checks.csv'):
    dc.setdefault((r['check'], r['row']), {})[r['key']] = float(r['value'])
same = [dc[('same_reactions', m)]['t1x_ratio'] for m in M]
want(res, 'this is not due to the choice of reactions (SI, Table~S7)', '3.2 same reactions')
want(si, 'The factor is %s, close to' % rng(same, '%.1f', ' to '), 'S6 same reactions')
if max(same) >= min(float(ms[(m, 'force')]['ratio']) for m in M):
    bad.append('3.2: "not due to the choice of reactions" no longer holds')
for m in M:
    d = dc[('same_reactions', m)]
    want(si, '%-9s & %d & %d & %.1f & %.1f & %.2f [%.2f--%.2f] & %.1f' % (
        NAME[m], d['n_low'], d['n_high'], d['t1x_median_low'], d['t1x_median_high'], d['t1x_ratio'], d['t1x_ratio_lo'],
        d['t1x_ratio_hi'], d['located_ratio']), 'Table S7 ' + m)
for k in ('<0.2', '0.2-0.5', '0.5-1', '>=1'):
    d = dc[('force_agreement', k)]
    want(si, '& %s & %.2f & %.2f' % (th(d['n']), d['median_mev_a'], d['p95_mev_a']), 'Table S8 ' + k)
if not 0.05 <= dc[('force_agreement', '>=1')]['median_mev_a'] < 0.15:
    bad.append('discussion: "about 0.1 meV/A" no longer holds')
for k in ('<0.5', '0.5-1.0', '1.0-1.2', '>=1.2'):
    d = dc[('s2_located', k)]
    want(si, '& %d & %.2f & %.2f--%.2f & %d & %d & %d' % (d['n'], d['s2_median'], d['s2_p05'], d['s2_p95'], d['share_closed'],
                                                         d['share_partly'], d['share_full']), 'Table S9 ' + k)

# --- saddle_robustness.csv: SI Table S10 (first-order saddle points only)
sr = {(r['subset'], r['model'], r['quantity']): r for r in rows('saddle_robustness.csv')}
fr = lambda r: '%.2f [%.2f--%.2f]' % (float(r['ratio']), float(r['ratio_lo']), float(r['ratio_hi']))
for m in M:
    s = sr[('saddle', m, 'force')]
    want(si, '%-9s & %s & %s & %s & %s & %s & %s' % (NAME[m], s['n_low'], s['n_high'], fr(ms[(m, 'force')]), fr(s),
                                                 fr(ms[(m, 'barrier')]), fr(sr[('saddle', m, 'barrier')])), 'Table S10 ' + m)
    for q in ('force', 'barrier'):
        if abs(float(sr[('all', m, q)]['ratio']) - float(ms[(m, q)]['ratio'])) > 0.005:
            bad.append('saddle_robustness.csv: subset all differs from model_ts_summary.csv (%s %s)' % (m, q))
sq = lambda sub, q: [float(sr[(sub, m, q)]['ratio']) for m in M]
want(si, 'For the forces, the factor is %s, against %s for all located transition states. For the barriers, it is %s, against %s.' % (
    rng(sq('saddle', 'force'), '%.1f', ' to '), rng(sq('all', 'force'), '%.1f', ' to '),
    rng(sq('saddle', 'barrier'), '%.1f', ' to '), rng(sq('all', 'barrier'), '%.1f', ' to ')), 'S6 saddle points only')
want(dis, 'similar factors if only the first-order saddle points of the model are used (SI, Table~S10)', 'limitations saddle points')
for q in ('force', 'barrier'):
    for m in M:
        if not 0.8 <= float(sr[('saddle', m, q)]['ratio']) / float(sr[('all', m, q)]['ratio']) <= 1.4:
            bad.append('limitations: "similar factors" no longer holds (%s %s)' % (m, q))

# --- SI Tables S5 and S6
for r in rows('bs_vs_cs_matched.csv'):
    want(si, '%s/%s & %.2f [%.2f--%.2f] & %s & %.2f [%.2f--%.2f]' % (
        r['n_bs'], r['n_cs'], float(r['reg_factor']), float(r['reg_lo']), float(r['reg_hi']), r['n_pairs'],
        float(r['pair_ratio']), float(r['pair_lo']), float(r['pair_hi'])), 'Table S5 %s %s' % (r['model'], r['quantity']))
for r in rows('label_robustness.csv'):
    if r['set'] == 'without40':
        want(si, '& %s & %.1f & %.1f' % (r['n_high'], float(r['median_high']), float(r['ratio'])),
             'Table S6 %s %s %s' % (r['where'], r['model'], r['quantity']))

# --- Methods: counts
import collections
import statistics as st

met = text('methods.tex')
fodr = rows('fod_ts_all.csv')
lab = rows('label_all.csv')
ok = [r for r in lab if r['status'] == 'ok']
nfod = {r['rxn']: float(r['nfod']) for r in fodr}
xs = [nfod[r['rxn']] for r in lab]


def c(n):
    return '{:,}'.format(int(n))


want(met, 'a dataset of %s gas-phase reactions' % c(len(fodr)), 'Methods reactions')
want(met, 'We recompute all %s transition states' % c(len(lab)), 'Methods TS')
want(met, 'Multireference character of %s Transition1x' % c(len(lab)), 'Figure 1 caption')
want(met, 'Only %d\\,\\%% have $N_\\mathrm{FOD} \\geq 0.5$ and %d\\,\\%% have' % (
    round(100 * sum(x >= 0.5 for x in xs) / len(xs)), round(100 * sum(x >= 1 for x in xs) / len(xs))), 'Methods shares')
want(met, 'at %s of the %s transition states' % (c(sum(r['class_omol'] == r['class_ours'] for r in ok)), c(len(ok))), 'Methods class agreement')
cand = {}
for n in ('s2pos', 'cshigh', 'twins', 'base'):
    for r in rows('stab_%s_orca6.csv' % n):
        cand[r['rxn']] = r['group_ours']
want(met, 'the spin class for %s candidate reactions' % c(len(cand)), 'Methods candidates')
sel = rows('d24_set.csv') + rows('d29_set.csv')
for g, name in (('baseline', 'Baseline'), ('bs', 'Broken-symmetry'), ('closed', 'Closed-shell twins'), ('high', 'High multireference')):
    v = [float(r['nfod']) for r in sel if r['group'] == g]
    want(met, '%s & %d &' % (name, len(v)), 'Table 1 n ' + g)
    want(met, '& %.2f--%.2f &' % (min(v), max(v)), 'Table 1 range ' + g)
want(met, 'Total & %d &' % len(sel), 'Table 1 total')
found = {r['rxn'] for r in lab}
mt = [r for r in rows('mace_t1x_ts_errors.csv') if r['split'] == 'train' and r['rxn'] in found]
want(met, 'at the %s Transition1x transition states of its training split' % c(len(mt)), 'Methods control n')
so = rows('search_outcomes.csv')
conv = [r for r in so if r['converged'] == '1']
want(met, 'Of the %s searches (510 reactions, four models), %s located' % (c(len(so)), c(len(conv))), 'Methods searches')

# --- SI Section S1
g = rows('orca6_gate.csv')
med = lambda k: st.median(abs(float(r[k])) for r in g)
mx = lambda k: max(abs(float(r[k])) for r in g)
want(si, 'We recomputed %d Transition1x' % len(g), 'S1 n')
want(si, '(%d closed-shell, %d broken-symmetry)' % (sum(r['group_omol'] == 'closed' for r in g), sum(r['group_omol'] == 'bs' for r in g)), 'S1 classes')
want(si, 'ORCA 6.0.1 vs OMol25 & %.3f & %.3f & %.4f & %.3f' % (med('dE6omol_mev'), mx('dE6omol_mev'), med('dF6omol'), mx('dF6omol')), 'Table S1 row 1')
want(si, 'ORCA 6.0.1 vs ORCA 5.0.4 & %.4f & %.3f & %.4f & %.3f' % (med('dE65_mev'), mx('dE65_mev'), med('dF65'), mx('dF65')), 'Table S1 row 2')
of = rows('orca_failures.csv')
cnt = collections.Counter((r['set'], r['outcome']) for r in of)
want(si, 'Of 17 test calculations that ran to the end, 9 aborted', 'S1 ORCA 6.0.0')
if (cnt[('orca600', 'aborted')], cnt[('orca600', 'aborted')] + cnt[('orca600', 'normal')]) != (9, 17):
    bad.append('S1 ORCA 6.0.0: file says %s' % dict(cnt))
want(si, 'Of the %s calculations, %s finished. In %d, the iterative solver' % (c(len(lab)), c(len(ok)), cnt[('label_all', 'stab_diverged')]), 'S1 failures')
want(si, 'In %d, the stability analysis found a slightly negative eigenvalue' % cnt[('label_all', 'restart_same')], 'S1 restart')
want(si, 'In %d, the first SCF did not converge' % cnt[('label_all', 'scf_failed')], 'S1 scf')
ev = [float(r['eigenvalue']) for r in of if r['outcome'] == 'restart_same']
want(si, '($-%.5f$ to $-%.4f$\\,E$_\\mathrm{h}$)' % (-max(ev), -min(ev)), 'S1 eigenvalues')
fx = [float(r['nfod']) for r in of if r['set'] == 'label_all']
want(si, 'have $N_\\mathrm{FOD}$ between %.2f and %.2f' % (min(fx), max(fx)), 'S1 failed N_FOD')
agree = [r for r in ok if abs(float(r['d_e_mev'])) <= 1]
want(si, 'At the %s transition states where the energy agrees' % c(len(agree)), 'S1 agree')
want(si, 'is %.5f\\,eV/\\AA{} in the median' % st.median(float(r['f_mae']) for r in agree), 'S1 f_mae')
want(si, 'single force component is %.2f\\,eV/\\AA{}' % max(float(r['f_max']) for r in agree), 'S1 f_max')
big = [float(r['s2_omol']) for r in agree if float(r['f_max']) > 0.02]
want(si, 'The %d transition states with a difference above 0.02' % len(big), 'S1 n above 0.02')
want(si, '(%.3f--%.2f)' % (min(big), max(big)), 'S1 s2 range')
low = [r for r in ok if float(r['d_e_mev']) < -1]
want(res, 'For the other %d, the stability analysis finds a lower SCF solution, by %.0f\\,meV' % (
    len(low), -st.median(float(r['d_e_mev']) for r in low)), '3.4 lower solutions')
if any(float(r['d_e_mev']) > 1 for r in ok):
    bad.append('3.4: an energy of ours is above the OMol25 label')

# --- SI Section S2
allsel = set()
for n, lab_ in (('s2pos', 'All reactions with $\\langle S^2\\rangle > 0.001$'), ('cshigh', '$N_\\mathrm{FOD} > 0.5$'),
                ('twins', 'of nearest $N_\\mathrm{FOD}$'), ('base', '$N_\\mathrm{FOD} < 0.2$')):
    a, b = rows(n + '_selection.csv'), rows('stab_%s_orca6.csv' % n)
    allsel |= {r['rxn'] for r in a}
    want(si, '%s & %s & %s \\\\' % (lab_, c(len(a)), c(len(b))), 'Table S2 ' + n)
want(si, 'so %s reactions were selected, and the calculation finished for %s of them' % (c(len(allsel)), c(len(cand))), 'S2 union')
want(si, 'Of these, %s are broken-symmetry and %s closed-shell' % (c(sum(v == 'bs' for v in cand.values())),
                                                                 c(sum(v == 'closed' for v in cand.values()))), 'S2 classes')
bins = collections.Counter(r['bin'] for r in sel if r['group'] == 'bs')
want(si, '%d with 1--10\\,meV, %d with 10--43\\,meV, %d with 43--300\\,meV and %d above 300\\,meV' % (
    bins['1-10'], bins['10-43'], bins['43-300'], bins['>300']), 'S2 depth bins')
nf = {r['rxn']: float(r['nfod']) for r in sel}
dd = [abs(nf[r['rxn']] - nf[r['partner']]) for r in sel if r['group'] == 'bs']
want(si, 'differs by %.4f in the median and by %.3f at most' % (st.median(dd), max(dd)), 'S2 twin distance')
bs1 = [r for r, v in cand.items() if v == 'bs' and nfod[r] >= 1]
bsg = {r['rxn'] for r in sel if r['group'] == 'bs'}
want(si, 'Of the %d broken-symmetry candidates with $N_\\mathrm{FOD} \\geq 1$, only %d are in the broken-symmetry group, and none has $N_\\mathrm{FOD}$ above %.2f' % (
    len(bs1), sum(r in bsg for r in bs1), max(nf[r] for r in bsg)), 'S2 high group')

# --- SI Section S4
fail = [r for r in so if r['converged'] == '0']
string = [r for r in fail if r['status'] == 'fsm_error']
per = collections.Counter(r['rxn'] for r in string)
want(si, 'Of the %d failures, %d occurred while the freezing string was built' % (len(fail), len(string)), 'S4 failures')
want(si, 'These failures come from %d reactions, %d of which fail on all four models' % (len(per), sum(v == 4 for v in per.values())), 'S4 reactions')
ng = lambda grp: (sum(r['group'] == grp for r in fail), sum(r['group'] == grp for r in so))
want(si, '(%d of %d searches, against %d of %d for the baseline, %d of %d for the closed-shell twins and %d of %d for the broken-symmetry group)' % (
    ng('high') + ng('baseline') + ng('closed') + ng('bs')), 'S4 failures by group')
nF, nB = len(rows('d37_forces.csv')), len(rows('d40_barriers.csv'))
want(si, 'For %d of these, the DFT gradient calculation did not finish, leaving %s located' % (len(conv) - nF, c(nF)), 'S4 forces')
want(si, 'For %d more, the DFT gradient at the reactant is missing, leaving %s barriers' % (nF - nB, c(nB)), 'S4 barriers')
order = ('route', 'one_end', 'same_end', 'elsewhere', 'no_mode', 'multi', 'unconverged')
share = {}
for grp, name in (('baseline', 'Baseline'), ('closed', 'Closed-shell twins'), ('bs', 'Broken-symmetry'), ('high', 'High multireference')):
    q = [r for r in conv if r['group'] == grp]
    k = collections.Counter(r['cls'] for r in q)
    share[grp] = round(100 * k['route'] / len(q))
    want(si, '%s & %d & %s \\\\' % (name, len(q), ' & '.join('%d' % round(100 * k[o] / len(q)) for o in order)), 'Table S4 ' + grp)
want(dis, 'falls from %d\\,\\%% in the baseline group to %d\\,\\%% in the high-multireference group' % (share['baseline'], share['high']),
     'Limitations intended share')

# --- SI Section S6: correlations
cc2 = collections.defaultdict(dict)
for r in rows('cause_checks.csv'):
    cc2[r['quantity']][r['model']] = float(r['value'])
om = lambda q: [cc2[q][m] for m in M]


def span(v, sep=' to ', fmt='%.2f'):
    a, b = sorted(v, key=abs)[0], sorted(v, key=abs)[-1]
    return (fmt % a + sep + fmt % b).replace('-', '$-$' if sep == ' to ' else '-')


want(si, 'with the gap is $-%.2f$ to $-%.2f$ for the OMol25 models and $-%.2f$ for MACE-T1x' % (
    min(map(abs, om('rho_err_gap'))), max(map(abs, om('rho_err_gap'))), abs(cc2['rho_err_gap']['mace-t1x'])), 'S6 gap')
allm = lambda q: om(q) + [cc2[q]['mace-t1x']]
want(si, 'With $N_\\mathrm{FOD}$ it is %.2f to %.2f' % (min(allm('rho_err_nfod')), max(allm('rho_err_nfod'))), 'S6 nfod')
want(si, 'strongly correlated ($-%.2f$)' % abs(cc2['rho_gap_nfod']['esen']), 'S6 gap-nfod')
want(si, 'are $-%.2f$ to $-%.2f$ between error and gap and %.2f to %.2f between error and $N_\\mathrm{FOD}$' % (
    min(map(abs, allm('partial_err_gap_given_nfod'))), max(map(abs, allm('partial_err_gap_given_nfod'))),
    min(allm('partial_err_nfod_given_gap')), max(allm('partial_err_nfod_given_gap'))), 'S6 partial')
lb = cc2
want(si, 'correlates with $N_\\mathrm{FOD}$ (%.2f) and with the share of broken-symmetry structures (%.2f)' % (
    lb['rho_jump_nfod']['labels'], lb['rho_jump_fracbs']['labels']), 'S6 switches')
want(si, 'rate of switches (%.2f--%.2f), but only weakly once $N_\\mathrm{FOD}$ is given (%.2f--%.2f)' % (
    min(om('rho_err_jump')), max(om('rho_err_jump')), min(om('partial_err_jump_given_nfod')), max(om('partial_err_jump_given_nfod'))), 'S6 switch error')
want(si, 'remains at %.2f--%.2f when' % (min(om('partial_err_nfod_given_jump')), max(om('partial_err_nfod_given_jump'))), 'S6 nfod given switch')
want(si, 'correlates with the force error (%.2f--%.2f) but not with $N_\\mathrm{FOD}$ (%.2f)' % (
    min(om('rho_err_roughness')), max(om('rho_err_roughness')), lb['rho_roughness_nfod']['labels']), 'S6 roughness')

print('%d Beanstandungen' % len(bad))
for b in bad:
    print('  ' + b)
sys.exit(1 if bad else 0)

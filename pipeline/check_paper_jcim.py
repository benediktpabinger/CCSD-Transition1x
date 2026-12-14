"""Check the numbers of the JCIM manuscript (docs/paper_jcim) against the results files.

Covers the abstract, Results 3.1-3.5, the Discussion and Conclusion ranges, main-text Tables 2 and 3 and SI Tables
S5-S9. Not covered yet: Methods counts (reactions, searches), SI Sections S1-S4 and the correlations of Section S6.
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
want(res, 'the factor is %s (SI, Table~S7)' % rng(same, '%.1f', ' to '), '3.2 same reactions')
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

# --- SI Tables S5 and S6
for r in rows('bs_vs_cs_matched.csv'):
    want(si, '%s/%s & %.2f [%.2f--%.2f] & %s & %.2f [%.2f--%.2f]' % (
        r['n_bs'], r['n_cs'], float(r['reg_factor']), float(r['reg_lo']), float(r['reg_hi']), r['n_pairs'],
        float(r['pair_ratio']), float(r['pair_lo']), float(r['pair_hi'])), 'Table S5 %s %s' % (r['model'], r['quantity']))
for r in rows('label_robustness.csv'):
    if r['set'] == 'without40':
        want(si, '& %s & %.1f & %.1f' % (r['n_high'], float(r['median_high']), float(r['ratio'])),
             'Table S6 %s %s %s' % (r['where'], r['model'], r['quantity']))

print('%d Beanstandungen' % len(bad))
for b in bad:
    print('  ' + b)
sys.exit(1 if bad else 0)

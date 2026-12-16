import json, os, re, glob
R = os.path.expanduser('~/tp_smolvla/runs'); L = os.path.expanduser('~/tp_smolvla/run_logs')
TASKS = ['T%d' % i for i in range(1, 11)]
def from_eps(path, task):
    f = os.path.join(path, 'episodes.json')
    if not os.path.exists(f): return None
    return {e['seed']: bool(e['success']) for e in json.load(open(f)) if e['task'] == task}
pat = re.compile(r'\[(T\d+)\] episode \d+/\d+ seed (\d+): (SUCCESS|FAIL\w*|fail\w*)')
def from_log(session, task, lo=None, hi=None):
    out = {}
    for line in open(os.path.join(L, session + '.log'), errors='ignore'):
        m = pat.search(line)
        if m and m.group(1) == task:
            s = int(m.group(2))
            if (lo is None or s >= lo) and (hi is None or s <= hi):
                out[s] = m.group(3) == 'SUCCESS'
    return out
def t9fill(name, ranges):
    d = {}
    for a, b in ranges:
        r = from_eps(f'{R}/t9fill_{name}_{a}_{b}/T9', 'T9')
        if r is None: r = from_log(f'tp_t9fill_{name}_{a}_{b}', 'T9', a, b); r['_partial'] = True
        d.update(r)
    return d
G = {}
full3 = [(100000, 100016), (100017, 100033), (100034, 100049)]
for name, key in [('kyunghan_100k', 'K'), ('WP_gw3_fs01_100k', 'WP')]:
    g = {t: from_eps(f'{R}/eval_{name}/{t}', t) for t in TASKS if t != 'T9'}
    g['T9'] = t9fill(name, full3)
    G[key] = g
for name, key in [('W_graspweight3_100k', 'W'), ('P_foresight01_100k', 'P')]:
    g = {}
    for t in TASKS:
        if t == 'T9':
            d = from_log(f'tp_{name}_b_T9', 'T9', 100000, 100025)
            d.update(t9fill(name, [(100026, 100033), (100034, 100041), (100042, 100049)]))
            g[t] = d
        elif t == 'T5':
            g[t] = from_eps(f'{R}/eval_{name}_c/T5', 'T5')
        else:
            g[t] = from_eps(f'{R}/eval_{name}_b/{t}', t)
    G[key] = g
out = {k: {t: {str(s): v for s, v in (d or {}).items() if s != '_partial'} for t, d in g.items()} for k, g in G.items()}
json.dump(out, open(os.path.expanduser('~/tp_smolvla/run_logs/dell05_4groups_per_seed.json'), 'w'), indent=1)
for k, g in G.items():
    row = []; tot = n = 0
    for t in TASKS:
        d = {s: v for s, v in (g[t] or {}).items() if s != '_partial'}
        ok = sum(d.values()); tot += ok; n += len(d); row.append(f'{t}:{ok}/{len(d)}')
    print(k, ' '.join(row), f'TOTAL {tot}/{n}')

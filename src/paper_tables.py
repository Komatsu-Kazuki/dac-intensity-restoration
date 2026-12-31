"""Tables 1-3, 5 and 6 of the paper, computed from the per-structure results in results/paper/.
usage: python paper_tables.py"""
import json, os, csv, numpy as np
D = os.environ.get('RES', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'paper', ''))
SY = ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic']
HI = SY[2:]
def sysof(sg): return SY[int(np.searchsorted([2, 15, 74, 142, 167, 194, 230], sg))]
def L(f): return [r for r in json.load(open(D + f + '.json')) if 'AI' in r]
md = lambda S, k: float(np.median([r[k] for r in S])); f2 = lambda v: f'{v:.2f}'; pc = lambda v: f'{100 * v:.0f}%'
ok = lambda S, v: np.array([r[v + ':atoms'] >= .8 for r in S], float); mean = lambda S, k: float(np.mean([r[k] for r in S]))
def ci(d, seed=0):   # paired bootstrap, percent points
    b = np.random.default_rng(seed).integers(0, len(d), (4000, len(d))); return 100 * d.mean(), *np.percentile(100 * d[b].mean(1), [2.5, 97.5])
# ---- Table 1
old = {r['id']: r for r in json.load(open(D + 'stage_old.json'))}; new = {r['id']: r for r in json.load(open(D + 'stage_new.json'))}
for f, T in (('base', old), ('base_new', new)):
    for r in json.load(open(D + f + '.json')):
        if r['id'] in T: T[r['id']].update({k: r[k] for k in ('pos', 'peak') if k in r})
for f in ('AL35', 'AH35'):
    for r in L(f): old[r['id']]['mem'] = r['R:mem']
if os.path.exists(D + 'stage_new_mem.json'):
    for r in json.load(open(D + 'stage_new_mem.json')): new[r['id']].update({k: r[k] for k in ('mem',) if k in r})
COL = ('pos', 'peak', 'mem', 'sparse', 'unet', 'net')
def t1(S):
    S = [r for r in S if 'net' in r]; m = [md(S, k) if k in S[0] else None for k in COL]; return dict(n=len(S), miss=mean(S, 'miss'), m=dict(zip(COL, m)), lt=float(np.mean([r['net'] < .5 for r in S])))
T1 = [(s, t1([r for r in old.values() if sysof(r['sg']) == s])) for s in SY] + [('all', t1(old.values()))]
T1n = [(s, t1([r for r in new.values() if sysof(r['sg']) in g])) for s, g in (('triclinic', SY[:1]), ('monoclinic', SY[1:2]), ('high', HI))]
def star(v):   # bold the best (after rounding) of a list
    r = [None if x is None else round(x, 2) for x in v]; b = min(x for x in r if x is not None); return ['–' if x is None else ('*' if x == b else '') + f2(x) for x in r]
def rows1(names):
    o = []
    for k, d in [(names[s], d) for s, d in T1] + [(names[s] + names['big'], d) for s, d in T1n]:
        v = star([d['m'][c] for c in COL]); v[-1] += f' ({pc(d["lt"])})'; o.append([k, str(d['n']), pc(d['miss'])] + v)
    return o
# ---- normalization (Table 2)
MN = [r for r in json.load(open(D + 'norm.json')) if 'R:sp:E' in r]
def rows2(names):
    o = []
    for s, g in (('triclinic', SY[:1]), ('monoclinic', SY[1:2]), ('high', HI)):
        S = [r for r in MN if r['system'] in g]; v = [md(S, 'R:' + k) for k in ('mem:raw', 'sp:raw', 'mem:E', 'sp:E')]
        o.append([names[s], str(len(S)), pc(mean(S, 'miss')) if 'miss' in S[0] else ''] + star(v[:2]) + star(v[2:]) + ['/'.join(f2(md(S, 'P:' + k)) for k in ('zero', 'mem:raw', 'sp:raw', 'mem:E', 'sp:E'))])
    return o
MNpos = {s: float(np.median([old[r['id']]['pos'] for r in MN if r['system'] in g])) for s, g in (('triclinic', SY[:1]), ('monoclinic', SY[1:2]), ('high', HI))}
# ---- structure solution (Table 3)
C = {}
for (pre, big), gs in ((('AL', 0), (('triclinic', SY[:1]), ('monoclinic', SY[1:2]))), (('AH', 0), (('high', HI),)), (('AN', 1), (('triclinic', SY[:1]), ('monoclinic', SY[1:2])))):
    F = {r['id']: r for r in L(pre + '35')}
    for a in (35, 45, 55, 65):
        if not os.path.exists(D + f'{pre}{a}.json'): continue
        R = L(f'{pre}{a}')
        for s, g in gs:
            S = [r for r in R if r['system'] in g]
            if not S: continue
            fu = [F[r['id']] for r in S]; V = [v for v in ('zero', 'mem', 'sparse', 'AI') if v + ':atoms' in S[0]]
            C[s, big, a] = dict(n=len(S), miss=mean(S, 'miss'), full=float(ok(fu, 'full').mean()), ok={v: float(ok(S, v).mean()) for v in V}, cc={v: md(S, v + ':map2') for v in V}, R={v: md(S, 'R:' + v) for v in V if v != 'zero'},
                                dz=ci(ok(S, 'AI') - ok(S, 'zero')), ds=ci(ok(S, 'AI') - ok(S, 'sparse')))
def rows3(names):
    o = []
    for (s, big, a), d in sorted(C.items(), key=lambda t: (t[0][1], ('triclinic', 'monoclinic', 'high').index(t[0][0]), t[0][2])):
        g = lambda x, v, f: f(x[v]) if v in x else '–'; b = max(round(100 * x) for x in d['ok'].values())
        o.append([f'{a}°', names[s] + (names['big'] if big else ''), str(d['n']), pc(d['miss']), f2(d['R']['sparse']) + '/' + f2(d['R']['AI']), pc(d['full'])] + [('*' if v in d['ok'] and round(100 * d['ok'][v]) == b else '') + g(d['ok'], v, pc) for v in ('zero', 'mem', 'sparse', 'AI')] + ['/'.join(g(d['cc'], v, f2) for v in ('zero', 'mem', 'sparse', 'AI'))])
    return o
# ---- wavelength (Table 5)
W = {r['cod_id'] for r in csv.DictReader(open(D + 'wl.csv'))}; WL = {}
for w, f in (('0.4133', 'w0.4133'), ('0.4959', 'w0.4959'), ('0.6199', 'w0.6199'), ('0.7107', 'p35')):
    for s in SY[:2]:
        S = [r for r in L(f) if r['id'] in W and r['system'] == s]; WL[w, s] = dict(n=len(S), miss=mean(S, 'miss'), R=(md(S, 'R:sparse'), md(S, 'R:AI')), ok=[ok(S, v).mean() for v in ('zero', 'sparse', 'AI')], cc=(md(S, 'zero:map2'), md(S, 'AI:map2')))
def rows5(names, lab):
    o = []
    for w in ('0.4133', '0.4959', '0.6199', '0.7107'):
        r = [lab[w]]
        for s in SY[:2]: d = WL[w, s]; r += [pc(d['miss']), f'{f2(d["R"][0])}/{f2(d["R"][1])}', '/'.join(f'{100 * x:.0f}' for x in d['ok']) + '%', f'{f2(d["cc"][0])} → {f2(d["cc"][1])}']
        o.append(r)
    return o
# ---- measured intensities (Table 6)
MS = {}
for a in (35, 55):
    fc = {r['id']: r for r in L(f'm{a}_fc')}
    for s, g in (('triclinic', SY[:1]), ('monoclinic', SY[1:2]), ('high', HI), ('all', SY)):
        S = [r for r in L(f'm{a}_fo') if r['system'] in g and r['id'] in fc]; K = [fc[r['id']] for r in S]
        MS[a, s] = dict(n=len(S), miss=mean(S, 'miss'), R=(md(S, 'R:sparse'), md(K, 'R:AI'), md(S, 'R:AI')), ok={v: float(ok(S, v).mean()) for v in ('full', 'zero', 'mem', 'sparse', 'AI')}, calc=float(ok(K, 'AI').mean()), cc={v: md(S, v + ':map2') for v in ('zero', 'sparse', 'AI')}, dz=ci(ok(S, 'AI') - ok(S, 'zero')), ds=ci(ok(S, 'AI') - ok(S, 'sparse')))
def rows6(names):
    return [[f'{a}° {names[s]}', str(d['n']), pc(d['miss']), '/'.join(f2(x) for x in d['R'])] + [pc(d['ok'][v]) for v in ('full', 'zero', 'mem', 'sparse')] + [f"{pc(d['calc'])}/{pc(d['ok']['AI'])}", f"{f2(d['cc']['zero'])} → {f2(d['cc']['sparse'])}/{f2(d['cc']['AI'])}"] for (a, s), d in MS.items() if s != 'all']
if __name__ == '__main__':
    n = dict(zip(SY, SY)); n.update(high='ortho.–cubic', all='All', big=' (> 600 Å³)')
    for t in (rows1(n), rows2(n), rows3(n), rows5(n, {w: w for w in ('0.4133', '0.4959', '0.6199', '0.7107')}), rows6(n)):
        for r in t: print(r)
        print()
    print(MNpos); [print(k, [round(x, 1) for x in d['dz'] + d['ds']]) for k, d in {**C, **MS}.items()]

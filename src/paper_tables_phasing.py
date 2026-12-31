"""Phasing without fixed estimates (Sections 2.9 and 3.10, Table 8, Tables S5-S7), computed from the per-structure results in results/paper/.
usage: python paper_tables_phasing.py"""
import json, os, numpy as np
D = os.environ.get('RES', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'paper', '')); F = 'soft:w=.5,sym=.5,pk=.8,w2=.5,s2=.4'; NF = 'free:sym=.5,pk=.8,w2=0'; SP = F + ',src=sp'; FU = 'fix:src=full,sym=.5,pk=.8,w2=.5,s2=.4'
L = lambda f: [r for r in json.load(open(D + f + '.json')) if 'm' in r]
best = lambda r, m: float(min(r['m'][m])[1] >= .8); per = lambda r, m: float(np.mean([t[1] >= .8 for t in r['m'][m]]))
def ci(d, seed=0): d = np.asarray(d, float); b = np.random.default_rng(seed).integers(0, len(d), (10000, len(d))); return (100 * d.mean(), *np.percentile(100 * d[b].mean(1), [2.5, 97.5]))
def test(k): a = {r['id']: r for r in L('T_' + k)}; b = {r['id']: r for r in L('U_' + k)}; return [dict(a[i], m={**a[i]['m'], **b[i]['m']}) for i in a]
t, m, h, M = test('tri'), test('mono'), test('high'), L('M35'); s = lambda S, g: [r for r in S if (r['vol'] > 600) == g]; q = lambda a, b: [r for r in M if a <= r['sg'] <= b]
SETS = dict(ts=s(t, False), tl=s(t, True), ms=s(m, False), ml=s(m, True), h=h, c=t + m + h, mt=q(1, 2), mm=q(3, 15), mh=q(16, 230), M=M); R = {}
for k, S in SETS.items():
    V = dict(none='free', fix='fix', mid='soft:w=.5', pn=NF, ps=SP, net=F, full=FU); o = {v: 100 * np.mean([best(r, x) for r in S]) for v, x in V.items() if x in S[0]['m']}
    R[k] = dict(n=len(S), miss=100 * np.mean([r['miss'] for r in S]), ok=o, proc=ci([best(r, NF) - best(r, 'free') for r in S]), comp=ci([best(r, F) - best(r, NF) for r in S]), fix=ci([best(r, F) - best(r, 'fix') for r in S]), none=ci([best(r, F) - best(r, 'free') for r in S]), lost=sum(best(r, 'free') > best(r, F) for r in S))
import gemmi
cen = lambda r: gemmi.find_spacegroup_by_number(r['sg']).is_centrosymmetric()
AC = {k: [r for r in S if not cen(r)] for k, S in (('c', SETS['c']), ('M', M))}; AC = {k: dict(n=len(S), **{v: 100 * np.mean([best(r, x) for r in S]) for v, x in (('fix', 'fix'), ('net', F))}) for k, S in AC.items()}
RP = {}
for k in ('RM', 'RL'):
    X = [{r['id']: r for r in L(f'{k}{j}')} for j in range(1, 6)]; I = sorted(X[0]); P = {v: np.array([np.mean([per(x[i], v) for x in X]) for i in I]) for v in (NF, F)}; B = {v: np.array([np.mean([best(x[i], v) for x in X]) for i in I]) for v in (NF, F)}
    RP[k] = dict(n=len(I), per=(100 * P[NF].mean(), 100 * P[F].mean(), ci(P[F] - P[NF])), best=(100 * B[NF].mean(), 100 * B[F].mean(), ci(B[F] - B[NF])), up=int((P[F] > P[NF]).sum()), down=int((P[F] < P[NF]).sum()), never=(int((P[NF] == 0).sum()), int((P[F] == 0).sum())))
dl = {}
for j in range(10):
    for v, x in L(f'dl_{j}')[0]['m'].items(): dl.setdefault(v, []).extend(y[1] >= .8 for y in x)
DL = {k: (100 * np.mean(dl[v]), len(dl[v])) for k, v in dict(none='free', fix='fix', pn=NF, ps=SP, net=F).items()}
def val(f, big): S = s(L(f), big); return len(S), ({v: 100 * np.mean([per(r, v) for r in S]) for v in S[0]['m']} if S else {})
pt = lambda v: f'{v:.0f}%'; sg = lambda v: f'{v:+.0f}'.replace('-', '−'); iv = lambda c, sep='〜': f'{c[1]:.0f}{sep}{c[2]:.0f}'.replace('-', '−')
def rows8(names):
    o = []
    for k in ('ts', 'tl', 'ms', 'ml', 'h', 'c', 'mt', 'mm', 'mh', 'M'):
        r = R[k]; x = r['ok']; c = r['comp']; star = '*' if c[1] > 0 else ''; f = lambda v: f'{v:.0f}'.replace('-', '−')
        o.append([names[k], str(r['n']), pt(r['miss'])] + [pt(x[v]) for v in ('none', 'fix', 'pn', 'ps', 'net')] + [pt(x['full']) if 'full' in x else '–', sg(r['proc'][0]), f'{star}{sg(c[0])} [{f(c[1])}, {f(c[2])}]'])
    return o
if __name__ == '__main__':
    for r in rows8({k: k for k in R}): print(r)
    print({k: [np.round(v['fix'], 1), np.round(v['none'], 1), v['lost'], round(v['ok']['mid'])] for k, v in R.items()}); print(AC); print(RP); print(DL)

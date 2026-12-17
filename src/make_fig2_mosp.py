"""Fig. 2 (MoKa, final model mo_sp): CF success rate and map CC vs DAC half-angle.
full / zero / MEM from results/cf/mo2_angle_<a>_<part>.json (independent of the AI model);
sparse / AI from results/cf/mosp_angle_<a>_<part>.json (same structures and masks, matched by COD id)."""
import json, numpy as np, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
angles = [35, 45, 55, 65]
groups = [('triclinic', 'low', ['triclinic']), ('monoclinic', 'low', ['monoclinic']),
          ('ortho.–cubic', 'high', ['orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic'])]
var = [('full', 'full data', 'k', 'o', '-'), ('zero', 'no fill', '0.55', 's', '--'), ('mem', 'MEM fill', '#d08c2c', '^', ':'),
       ('sparse', 'sparse fill', '#3a9a5b', 'v', '-.'), ('unrolled', 'network fill', '#2c6fbb', 'D', '-')]
def load(a, part):
    old = {r['id']: r for r in json.load(open(f'results/cf/mo2_angle_{a}_{part}.json'))}
    rows = []
    for r in json.load(open(f'results/cf/mosp_angle_{a}_{part}.json')):
        if r['id'] not in old: continue
        o = dict(old[r['id']])
        for k in list(o):
            if k.startswith('unrolled') or k == 'R:unrolled': del o[k]
        for k, v in r.items():
            if k.startswith('sparse') or k.startswith('unrolled') or k in ('R:sparse', 'R:unrolled'): o[k] = v
        rows.append(o)
    return rows
fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
tab = {}
for c, (gname, part, syss) in enumerate(groups):
    for v, lab, col, mk, ls in var:
        ys, ms, ns = [], [], []
        for a in angles:
            d = [r for r in load(a, part) if r['system'] in syss]
            ns.append(len(d)); y = np.mean([r[v + ':atoms'] >= 0.8 for r in d]); ys.append(100 * y)
            ms.append(np.median([r[v + ':map2'] for r in d]))
            tab[(gname, a, v)] = (y, np.median([r[v + ':map2'] for r in d]), np.mean([r['miss'] for r in d]), len(d),
                                  np.median([r['R:' + v] for r in d]) if ('R:' + v) in d[0] else np.nan, float(np.mean([r[v + ':atoms'] for r in d])))
        err = [100 * np.sqrt(max(y / 100 * (1 - y / 100), 0.02) / n) for y, n in zip(ys, ns)]
        axs[0, c].errorbar(angles, ys, yerr=err if v == 'unrolled' else None, color=col, marker=mk, ls=ls, label=lab, capsize=3, ms=5)
        if v != 'full': axs[1, c].plot(angles, ms, color=col, marker=mk, ls=ls, label=lab, ms=5)
    miss = [100 * tab[(gname, a, 'zero')][2] for a in angles]
    axs[0, c].set_title(f'{gname} (n={ns[0]})\nmissing: ' + ', '.join(f'{m:.0f}%' for m in miss), fontsize=9)
    axs[0, c].set_ylim(0, 100); axs[1, c].set_ylim(0.4, 1.01); axs[1, c].set_xlabel('DAC half opening angle α (°)')
    axs[0, c].grid(alpha=0.3); axs[1, c].grid(alpha=0.3); axs[1, c].set_xticks(angles)
axs[0, 0].set_ylabel('① structures solved by CF (%)'); axs[1, 0].set_ylabel('② map CC with full-data map')
axs[0, 0].legend(fontsize=8, loc='lower right'); axs[1, 0].legend(fontsize=8, loc='lower right')
plt.tight_layout(); plt.savefig('figures/fig2_angle_mosp.png', dpi=300)
out = {f'{g}|{a}|{v}': dict(solved=t[0], map2=t[1], miss=t[2], n=t[3], R=t[4], atoms=t[5]) for (g, a, v), t in tab.items()}
json.dump(out, open('results/cf/mosp_angle_summary.json', 'w'), indent=1, default=float)
for k, t in out.items(): print(k, {kk: round(float(vv), 3) for kk, vv in t.items()})

import json, sys, numpy as np
tag = sys.argv[1]; wls = ['0.4', '0.4133', '0.4959', '0.5', '0.6', '0.6199', '0.7107']
print(f"{'wl':7s} {'grp':6s} {'n':>3s} {'miss':>5s} {'R_AI':>6s} {'zero':>6s} {'AI':>6s} {'map0':>6s} {'mapAI':>6s}")
out = {}
for w in wls:
    for g, sy in (('tri', ['triclinic']), ('mono', ['monoclinic']), ('high', None)):
        f = f'runs/cf/wl_{tag}_{w}_{"high" if g == "high" else "low"}.json'
        try: d = json.load(open(f))
        except Exception: continue
        rs = [r for r in d if sy is None or r['system'] in sy]
        s = dict(n=len(rs), miss=np.mean([r['miss'] for r in rs]), R=np.median([r['R:unrolled'] for r in rs]),
                 zero=np.mean([r['zero:atoms'] >= 0.8 for r in rs]), ai=np.mean([r['unrolled:atoms'] >= 0.8 for r in rs]),
                 m0=np.median([r['zero:map2'] for r in rs]), m1=np.median([r['unrolled:map2'] for r in rs]))
        out[f'{w}_{g}'] = s
        print(f"{w:7s} {g:6s} {s['n']:3d} {s['miss']:5.2f} {s['R']:6.3f} {s['zero']:6.2f} {s['ai']:6.2f} {s['m0']:6.3f} {s['m1']:6.3f}")
json.dump(out, open(f'runs/cf/wl_{tag}_summary.json', 'w'), indent=1)

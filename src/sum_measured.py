import json, sys, numpy as np, collections
d = json.load(open(sys.argv[1])); rows = d['rows']
grp = collections.OrderedDict([('triclinic', ['triclinic']), ('monoclinic', ['monoclinic']), ('orthorhombic-cubic', ['orthorhombic','tetragonal','trigonal','hexagonal','cubic'])])
out = {}
for g, ss in list(grp.items()) + [('all', None)]:
    rs = [r for r in rows if ss is None or r['system'] in ss]
    if not rs: continue
    f = lambda k: np.mean([r[k] >= 0.8 for r in rs])
    md = lambda k: np.nanmedian([r.get(k, np.nan) for r in rs])
    out[g] = dict(n=len(rs), miss=np.mean([r['miss'] for r in rs]),
        calc_full=f('calc:full:atoms'), calc_zero=f('calc:zero:atoms'), calc_ai=f('calc:unrolled:atoms'),
        full=f('full:atoms'), zero=f('zero:atoms'), mem=f('mem:atoms'), ai=f('unrolled:atoms'),
        R_calc_ai=md('calc:R:unrolled'), R_mem=md('R:mem'), R_ai=md('R:unrolled'),
        map_zero=md('zero:map2'), map_mem=md('mem:map2'), map_ai=md('unrolled:map2'), map_calc_ai=md('calc:unrolled:map2'))
    print(g, {k: round(float(v), 3) for k, v in out[g].items()})
print('skipped', d['skipped'], 'median R_F2', np.median([r['R_F2'] for r in rows]), 'median cov', np.median([r['coverage'] for r in rows]))
json.dump(out, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1, default=float)

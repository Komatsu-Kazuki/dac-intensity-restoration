"""Compare intensity-completion baselines on the test split.
usage: python eval_intensity.py SHARD_DIR RUN_DIR CIF_DIR [--n 0] [--iters 30]
"""
import sys, os, json, argparse, collections, time
import numpy as np, gemmi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtal, train, intensity as it


def metrics(Ip, It, miss, N, grid, Pt):
    d = {}
    if miss.any():
        d['R'] = float(np.abs(Ip[miss] - It[miss]).sum() / It[miss].sum())
        a, b = Ip[miss], It[miss]
        d['corr'] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 else 0.0
    d['pcc'] = xtal.map_cc(Pt, it.patterson(Ip, N, grid))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('d'); ap.add_argument('run'); ap.add_argument('cifdir')
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--grid', type=int, default=48); ap.add_argument('--out', default='intensity_baselines.json')
    a = ap.parse_args()
    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    masks = np.load(os.path.join(a.d, f'masks_K4_a35_wl0.4959_n{len(D["id"])}.npy'))
    ids = json.load(open(os.path.join(a.run, 'split.json')))['test_ids']
    pos = {s: i for i, s in enumerate(D['id'])}
    te = [pos[s] for s in ids][: a.n or None]
    n3 = (2 * N + 1) ** 3
    rows = []; t0 = time.time()
    for c, i in enumerate(te):
        sid = str(D['id'][i])
        try:
            s = xtal.load_structure(os.path.join(a.cifdir, sid + '.cif'))
        except Exception:
            continue
        valid = D['valid'][i]
        known = np.unpackbits(masks[i, 0])[:n3].astype(bool).reshape(valid.shape) & valid
        It = np.abs(D['F'][i].astype(np.complex128)) ** 2 * valid
        absent, eps = it.absent_and_eps(str(D['hall'][i]), N)
        s2 = it.stol2_grid(s.cell, N)
        sf2 = it.sum_f2(s, s2)
        miss = valid & ~known & ~absent
        Pt = it.patterson(It, N, a.grid)
        I_laue = np.where(known, It, 0)
        I_w, (k, B) = it.wilson_fill(I_laue, known, valid, absent, eps, sf2, s2)
        methods = {
            'laue': I_laue,
            'wilson': I_w,
            'patt_pos(0)': it.patterson_iterate(I_laue, known, valid, absent, N, a.grid, a.iters, 'pos'),
            'patt_pos(W)': it.patterson_iterate(I_w, known, valid, absent, N, a.grid, a.iters, 'pos'),
            'patt_trunc(W)': it.patterson_iterate(I_w, known, valid, absent, N, a.grid, a.iters, 'trunc', 0.05),
        }
        r = dict(id=sid, sg=int(D['sg'][i]), miss=float(miss.sum() / max((valid & ~absent).sum(), 1)), B=float(B))
        for name, Ip in methods.items():
            for kk, vv in metrics(Ip, It, miss, N, a.grid, Pt).items():
                r[f'{name}:{kk}'] = vv
        rows.append(r)
        if (c + 1) % 100 == 0: print(f'{c+1} done {time.time()-t0:.0f}s', flush=True)
    names = ['laue', 'wilson', 'patt_pos(0)', 'patt_pos(W)', 'patt_trunc(W)']
    g = collections.defaultdict(list)
    for r in rows: g[train.crystal_system(r['sg'])].append(r)
    g['ALL'] = rows
    summary = {}
    for metric, label in (('R', 'R(I) on missing (lower=better)'), ('corr', 'corr(I) on missing'), ('pcc', 'Patterson map CC')):
        print('\n' + label)
        print(f"{'system':13s} {'n':>4s} {'miss':>5s} " + ' '.join(f'{n:>14s}' for n in names))
        for k in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'ALL']:
            rs = g.get(k, [])
            if not rs: continue
            vals = []
            for n in names:
                v = [r[f'{n}:{metric}'] for r in rs if f'{n}:{metric}' in r and np.isfinite(r[f'{n}:{metric}'])]
                vals.append(float(np.mean(v)) if v else float('nan'))
                summary.setdefault(k, {})[f'{n}:{metric}'] = vals[-1]
            summary[k]['n'] = len(rs)
            print(f"{k:13s} {len(rs):4d} {np.mean([r['miss'] for r in rs]):5.2f} " + ' '.join(f'{v:14.3f}' for v in vals))
    json.dump({'summary': summary, 'rows': rows, 'args': vars(a)}, open(os.path.join(a.run, a.out), 'w'), indent=1)


if __name__ == '__main__':
    main()

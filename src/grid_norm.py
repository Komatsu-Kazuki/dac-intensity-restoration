"""MEM and sparse Patterson models with and without normalisation on the variable index cubes (as mem_norm.py).
usage: python grid_norm.py LIST.csv OUT.json [angle]"""
import os; os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, csv, json, functools
import numpy as np, scipy.fft as sf, torch, gemmi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid_cf as gc, grid_data as gd, grid_sparse as gs, train, xtal


def job(a):
    sid, path, seed, angle = a; torch.set_num_threads(1)
    try:
        gd.dac_measured = functools.partial(gc.DAC, alpha=angle); rec = gd.make(path, sid, seed, 1); D = gc.One(rec); N = rec['N']; G = 4 * N; A = D.item(0, 0, np.zeros(len(rec['I']), np.uint8))[6]
        I, W, known, use = A['I'], np.maximum(A['W'], 1e-12), A['known'], A['use']; miss = use & ~known; kn = known & use; eps = np.maximum(rec['eps'], 1); S = W / eps
        if miss.sum() < 5 or I[miss].sum() <= 0: return dict(id=sid, skip=True)
        h = gc.gridpos(N, G, rec['idx'].astype(np.int64) + (2 * N + 1) ** 3 // 2); Gm = {8: 48, 12: 64, 16: 80}[N]; w2 = np.r_[1, 2 * np.ones(len(I) - 1)]

        def sparse(y, c):
            fit = kn.copy(); fit[0] = False; p = (h[0] % 64) * 4096 + (h[1] % 64) * 64 + h[2] % 64; t = lambda v, d: torch.from_numpy(v.astype(d))[None]
            with torch.no_grad(): F, r = gs.fista(t(p, np.int64), t(fit, np.float32), t(y * fit, np.float32), 64, c, 400); return F.gather(1, r).clamp(min=0).numpy()[0].astype(float)
        y = np.where(use, I / S, 0); sc = float((w2 * I)[kn].sum() / w2[kn].sum())
        V = {'zero': np.where(kn, I, 0), 'mem:raw': gc.mem(I, kn, I[0], h, Gm), 'mem:E': gc.mem(y, kn, I[0] / W[0], h, Gm) * S, 'sp:raw': sparse(I / sc, .003) * sc, 'sp:E': sparse(y, .01) * S}
        patt = lambda v: sf.irfftn(gc.put(((v / W - 1) * use * (np.arange(len(I)) > 0)).astype(np.float32), h, G), s=(G,) * 3)
        ref = patt(I); r = dict(id=sid, system=train.crystal_system(rec['sg']), N=N, miss=float(2 * miss.sum() / (2 * use.sum() - 1)))
        for k, v in V.items():
            v = np.where(known, I, v) * use
            if k != 'zero': r['R:' + k] = float(np.abs(v - I)[miss].sum() / I[miss].sum())
            r['P:' + k] = float(np.corrcoef(patt(v).ravel(), ref.ravel())[0, 1])
        return r
    except Exception as e: return dict(id=sid, err=repr(e)[:200])


if __name__ == '__main__':
    from multiprocessing import Pool
    J = [(r['cod_id'], r['path'], int(r['seed']), float(sys.argv[3]) if len(sys.argv) > 3 else 35.) for r in csv.DictReader(open(sys.argv[1]))]
    with Pool(4) as p: R = p.map(job, J, 1)
    json.dump(R, open(sys.argv[2], 'w')); print(len(R), 'err', [r for r in R if 'err' in r][:3])

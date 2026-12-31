"""Baselines of the paper on the variable index cubes: positivity iteration and Patterson peak model (steps of prep_peaks.feature).
usage: python grid_base.py DATA_DIR SPLIT OUT.json [n_max]"""
import os; os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time
import numpy as np, scipy.fft as sf
from scipy.optimize import nnls
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid_train as gt, grid_cf as gc, train, patt_peaks as pp
D = None


def iterate(I0, known, use, h, G, iters):
    q = np.where(h[2] >= 0, h, -h); q = tuple(q % G); I = I0.copy()
    for _ in range(iters):
        P = np.maximum(sf.irfftn(gc.put(I, h, G).astype(np.float64), s=(G,) * 3), 0); I = np.where(known, I0, np.maximum(sf.rfftn(P)[q].real, 0)) * use
    return I


def job(i):
    try:
        a, b = D.off[i], D.off[i + 1]; N = int(D.N[i]); A = D.item(i, 0, np.zeros(b - a, np.uint8))[6]; I, W, known, use, s2 = (A[k] for k in ('I', 'W', 'known', 'use', 's2')); miss = use & ~known; r = dict(id=str(D.id[i]), sg=int(D.sg[i]), N=N)
        if miss.sum() == 0 or I[miss].sum() <= 0: return r
        h = gc.gridpos(N, 0, D.idx[a:b].astype(np.int64) + (2 * N + 1) ** 3 // 2); R = lambda v: float(np.abs(v[miss] - I[miss]).sum() / I[miss].sum()); w = np.where(known, I, W) * use; r['wilson'] = R(w); kn = known & use
        r['pos'] = R(iterate(w, known, use, h, {8: 48, 12: 64, 16: 80}[N], 30)); G = {8: 32, 12: 48, 16: 64}[N]; Ic = iterate(w, known, use, h, G, 15); S = W / np.maximum(D.eps[a:b], 1)
        mp = max(10, int(.03 * (2 * kn.sum() - 1))); sn = miss.sum() > .5 * use.sum(); m2 = np.r_[.5, np.ones(len(I) - 1)] ** .5
        for c in range(3):
            u, v = pp.find_peaks(np.maximum(sf.irfftn(gc.put(Ic, h, G).astype(np.float64), s=(G,) * 3), 0), mp); C = S[:, None] * np.cos(2 * np.pi * h.T @ u.T); q, _ = nnls(C[kn] * m2[kn, None], (I * m2)[kn], maxiter=20 * C.shape[1]); Im = np.maximum(C @ q, 0)
            if sn and miss.sum() > 8:
                sh = np.digitize(s2, np.quantile(s2[miss], np.linspace(0, 1, 9)[1:-1]))
                for b_ in range(8):
                    m = miss & (sh == b_)
                    if m.sum() and Im[m].sum() > 0: Im[m] *= W[m].sum() / Im[m].sum()
            Ic = np.where(kn, I, Im) * use
        r['peak'] = R(Ic); return r
    except Exception as e: return dict(id=str(D.id[i]), err=repr(e)[:200])


if __name__ == '__main__':
    from multiprocessing import Pool
    D = gt.Data(sys.argv[1], sparse=False); J = np.nonzero(D.split == sys.argv[2])[0]; J = J[np.random.default_rng(0).permutation(len(J))]; J = J[:int(sys.argv[4])] if len(sys.argv) > 4 else J; t = time.time(); R = []
    with Pool(int(os.environ.get('WORKERS', 4))) as p:
        for r in p.imap_unordered(job, J.tolist(), 4):
            R.append(r)
            if len(R) % 100 == 0: print(len(R), len(J), f'{time.time() - t:.0f}s', flush=True)
    json.dump(R, open(sys.argv[3], 'w')); print('err', [r for r in R if 'err' in r][:3])

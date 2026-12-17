"""Precompute per structure: eps*sum f^2 (no ADP) on the hkl cube, systematic-absence mask, s^2 grid.
usage: python prep_wilson.py SHARD_DIR CIF_DIR   -> SHARD_DIR/wilson.npz (aligned with load_shards order)
"""
import sys, os, time
import numpy as np, gemmi
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtal, train, intensity as it

N = 8


def job(args):
    i, sid, hall, cell, cifdir = args
    try:
        s = xtal.load_structure(os.path.join(cifdir, sid + '.cif'))
        s2 = it.stol2_grid(s.cell, N)
        absent, eps = it.absent_and_eps(hall, N)
        sf = it.sum_f2(s, s2)
        return i, (eps * sf).astype(np.float32), absent, s2.astype(np.float32), True
    except Exception:
        z = np.zeros((2 * N + 1,) * 3, np.float32)
        return i, z, z.astype(bool), z, False


def main(d, cifdir):
    D = train.load_shards(d)
    n = len(D['id'])
    W = np.zeros((n,) + (2 * N + 1,) * 3, np.float32); A = np.zeros(W.shape, bool); S = np.zeros(W.shape, np.float32)
    ok = np.zeros(n, bool)
    jobs = [(i, str(D['id'][i]), str(D['hall'][i]), D['cell'][i], cifdir) for i in range(n)]
    t = time.time()
    with Pool(4) as p:
        for c, (i, w, a, s2, f) in enumerate(p.imap_unordered(job, jobs, chunksize=32)):
            W[i], A[i], S[i], ok[i] = w, a, s2, f
            if (c + 1) % 5000 == 0: print(c + 1, f'{time.time()-t:.0f}s', flush=True)
    np.savez(os.path.join(d, 'wilson.npz'), W=W, absent=A, s2=S, ok=ok)
    print('ok', ok.sum(), '/', n)


if __name__ == '__main__':
    main(*sys.argv[1:3])

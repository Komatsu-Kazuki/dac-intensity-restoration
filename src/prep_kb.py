"""Precompute Wilson scale k and overall B for every (structure, mask) so the GPU data loader stays cheap.
usage: python prep_kb.py SHARD_DIR   -> SHARD_DIR/kB_K4.npy  (n, 4, 2)
"""
import sys, os, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti

G = {}


def init(d):
    G['D'] = train.load_shards(d)
    G['Wz'] = dict(np.load(os.path.join(d, 'wilson.npz')))
    G['M'] = np.load(train.wl_files(d, len(G['D']['id']))['masks'])


def job(i):
    D, Wz, M = G['D'], G['Wz'], G['M']
    N = (D['F'].shape[1] - 1) // 2; n3 = (2 * N + 1) ** 3
    valid = D['valid'][i]; absent = Wz['absent'][i]
    I = (np.abs(D['F'][i].astype(np.complex128)) ** 2) * valid
    W0 = Wz['W'][i].astype(np.float64); s2 = Wz['s2'][i].astype(np.float64)
    use = valid & ~absent & (W0 > 0)
    out = np.zeros((M.shape[1], 2))
    for k in range(M.shape[1]):
        known = np.unpackbits(M[i, k])[:n3].astype(bool).reshape(valid.shape) & valid
        out[k] = ti.fit_kB(I, W0, s2, known & use & (s2 > 0))
    return i, out


def main(d):
    n = len(train.load_shards(d)['id'])
    kB = np.zeros((n, 4, 2), np.float32); t = time.time()
    with Pool(4, initializer=init, initargs=(d,)) as p:
        for c, (i, o) in enumerate(p.imap_unordered(job, range(n), chunksize=64)):
            kB[i] = o
            if (c + 1) % 5000 == 0: print(c + 1, f'{time.time()-t:.0f}s', flush=True)
    np.save(train.wl_files(d, n)['kB'], kB); print('done', n)


if __name__ == '__main__':
    main(sys.argv[1])

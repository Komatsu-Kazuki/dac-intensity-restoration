"""Precompute the Patterson peak-model completion for every structure and DAC mask (input feature for the AI).

For each (structure, mask k): Wilson fill -> 15 positivity cycles (32^3) -> 3 peak-model cycles
(peaks <= 3% of the measured reflections; shell-wise Wilson normalisation of the missing part when >50% missing).
Stored as quantised E^2 = I/Wexp of the completed set: q = round(40*log1p(E^2)) (uint8), shape (n, K, (2N+1)^3).
-> SHARD_DIR/peaks_K4.npz   (key 'q')
usage: python prep_peaks.py SHARD_DIR [--procs 4] [--K 4]
"""
import sys, os, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, intensity as it, xtal, patt_peaks as pp
from multiprocessing import Pool

G = dict()


def feature(i, k):
    D, ds, hkl, N = G['D'], G['ds'], G['hkl'], G['N']
    x, y, known, use, cond, sg, I, Wexp = ds.item(i, k)
    kn = known & use; miss = use & ~known
    if kn.sum() < 10:
        return np.zeros(use.shape, np.uint8)
    valid = D['valid'][i]; absent = valid & ~use
    _, eps = it.absent_and_eps(str(D['hall'][i]), N)
    S = Wexp / np.maximum(eps, 1)
    Ic = it.patterson_iterate(np.where(known, I, Wexp) * use, known, valid, absent | ~use, N, 32, 15, 'pos')
    mp = max(10, int(0.03 * kn.sum()))
    shellnorm = miss.sum() > 0.5 * use.sum()
    s2 = x[3].astype(float)
    for c in range(3):
        try:
            Im, _ = pp.peak_model(Ic, kn, use, S, hkl, N, 32, mp)
        except Exception:
            break
        Im = np.maximum(Im, 0)
        if shellnorm and miss.sum() > 16:
            sh = np.digitize(s2, np.quantile(s2[miss], np.linspace(0, 1, 9)[1:-1]))
            for b in range(8):
                m = miss & (sh == b)
                if m.sum() and Im[m].sum() > 0: Im[m] *= Wexp[m].sum() / Im[m].sum()
        Ic = np.where(kn, I, Im) * use
    E2 = np.where(use & (Wexp > 0), Ic / np.maximum(Wexp, 1e-12), 0)
    E2 = np.nan_to_num(np.clip(E2, 0, 50))
    return np.round(40 * np.log1p(E2)).astype(np.uint8)


def job(args):
    i, K = args
    return i, np.stack([feature(i, k).reshape(-1) for k in range(K)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('d'); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--K', type=int, default=4); ap.add_argument('--only-test', action='store_true')
    a = ap.parse_args()
    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
    wf = train.wl_files(a.d, len(D['id']))
    masks = np.load(wf['masks']); kB = np.load(wf['kB'])
    keep = train.quality_filter(D, N) & Wz['ok']
    idx = np.nonzero(keep)[0]
    if a.only_test:
        idx = np.random.default_rng(0).permutation(idx)[:len(idx) // 20]
    G.update(D=D, N=N, hkl=xtal.hkl_cube(N).astype(float), ds=ti.DSI(D, Wz, masks, idx, N, False, kB=kB))
    n = len(D['id']); out = np.zeros((n, a.K, (2 * N + 1) ** 3), np.uint8); t = time.time()
    with Pool(a.procs) as p:
        for j, (i, q) in enumerate(p.imap_unordered(job, [(int(i), a.K) for i in idx], chunksize=32)):
            out[i] = q
            if (j + 1) % 2000 == 0: print(f'{j+1}/{len(idx)} {time.time()-t:.0f}s', flush=True)
    np.savez_compressed(wf['peaks'] if not a.only_test else os.path.join(a.d, 'peaks_test.npz'), q=out, ids=np.asarray(D['id']).astype(str))
    print('done', time.time() - t, flush=True)


if __name__ == '__main__':
    main()

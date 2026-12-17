"""Patterson peak-shape constraint: detect Patterson peaks of the current (completed) intensities and
replace the map by spherical, wedge-free peaks of the ideal shape, fitted to the measured intensities.

model:  I_model(h) = S(h) * sum_j w_j cos(2 pi h.u_j),   S(h) = k * sum f^2 * exp(-2 B s^2)  (= Wexp / eps)
  u_j : Patterson peak positions (local maxima of max(P,0), sub-voxel parabolic refinement)
  w_j >= 0 : fitted by NNLS to the measured (Laue-expanded) intensities
cycle:  I -> P -> peaks -> fit w -> missing I <- I_model (absences 0) -> [optional positivity cycles]
Start: Wilson fill + 30 positivity cycles (the current baseline 'pos').
usage: python patt_peaks.py SHARD_DIR OUT.json [--per-system 30] [--cycles 5] [--maxpk 1500]
"""
import sys, os, json, argparse, collections, time
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import nnls
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, intensity as it, xtal


def find_peaks(P, maxpk, rel=0.02):
    G = P.shape[0]
    mx = maximum_filter(P, size=3, mode='wrap')
    idx = np.argwhere((P == mx) & (P > rel * P.max()))
    v = P[tuple(idx.T)]; o = np.argsort(-v)[:maxpk]; idx, v = idx[o], v[o]
    pos = idx.astype(float)
    for ax in range(3):   # parabolic sub-voxel refinement
        e = np.zeros(3, int); e[ax] = 1
        pm = P[tuple(((idx - e) % G).T)]; pp = P[tuple(((idx + e) % G).T)]
        den = pm - 2 * v + pp
        pos[:, ax] += np.where(den < 0, 0.5 * (pm - pp) / np.where(den < 0, den, -1), 0)
    return pos / G, v


def peak_model(I, known, use, S, hkl, N, G, maxpk):
    P = np.maximum(it.patterson(I, N, G), 0)
    u, v = find_peaks(P, maxpk)
    h = hkl[use]                                   # (R,3)
    A = S[use][:, None] * np.cos(2 * np.pi * h @ u.T)   # (R, M)
    kn = known[use]
    w, _ = nnls(A[kn], I[use][kn], maxiter=20 * A.shape[1])
    out = np.zeros_like(I); out[use] = A @ w
    return out, len(v)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('d'); ap.add_argument('out')
    ap.add_argument('--per-system', type=int, default=30); ap.add_argument('--cycles', type=int, default=5)
    ap.add_argument('--maxpk', type=int, default=1500); ap.add_argument('--G', type=int, default=48)
    ap.add_argument('--systems', default=''); ap.add_argument('--pkfrac', type=float, default=0); ap.add_argument('--shellnorm', action='store_true')
    a = ap.parse_args()
    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
    masks = np.load(os.path.join(a.d, f'masks_K4_a35_wl0.4959_n{len(D["id"])}.npy'))
    kB = np.load(os.path.join(a.d, 'kB_K4.npy'))
    keep = train.quality_filter(D, N) & Wz['ok']
    perm = np.random.default_rng(0).permutation(np.nonzero(keep)[0]); te = perm[:len(perm) // 20]
    ds = ti.DSI(D, Wz, masks, te, N, False, kB=kB); hkl = xtal.hkl_cube(N).astype(float)
    cnt = collections.Counter(); rows = []; t0 = time.time()
    names = ['pos', 'peak', 'peak+pos']
    for i in te:
        sysn = train.crystal_system(int(D['sg'][i]))
        if cnt[sysn] >= a.per_system or (a.systems and sysn not in a.systems.split(',')): continue
        x, y, known, use, cond, sg, I, Wexp = ds.item(i, 0)
        miss = use & ~known
        if miss.sum() == 0 or I[miss].sum() <= 0: continue
        cnt[sysn] += 1
        valid = D['valid'][i]; absent = valid & ~use
        _, eps = it.absent_and_eps(str(D['hall'][i]), N)
        S = Wexp / np.maximum(eps, 1)
        I_w = np.where(known, I, Wexp) * use
        I_pos = it.patterson_iterate(I_w, known, valid, absent | ~use, N, a.G, 30, 'pos')
        R = lambda Ip: float(np.abs(Ip[miss] - I[miss]).sum() / I[miss].sum())
        r = dict(system=sysn, miss=float(miss.sum() / use.sum()), pos=R(I_pos))
        Ic = I_pos.copy()
        for c in range(a.cycles):
            mp = a.maxpk if a.pkfrac <= 0 else max(10, min(a.maxpk, int(a.pkfrac * (known & use).sum())))
            Im, npk = peak_model(Ic, known & use, use, S, hkl, N, a.G, mp)
            Im = np.maximum(Im, 0)
            if a.shellnorm:   # keep the Wilson mean of the missing reflections per resolution shell
                s2 = x[3].astype(float); edges = np.quantile(s2[miss], np.linspace(0, 1, 9)[1:-1])
                sh = np.digitize(s2, edges)
                for b in range(8):
                    m = miss & (sh == b)
                    if m.sum() and Im[m].sum() > 0: Im[m] *= Wexp[m].sum() / Im[m].sum()
            Ic = np.where(known & use, I, Im) * use
            r[f'peak_c{c}'] = R(Ic)
        r['peak'] = R(Ic); r['npk'] = npk
        r['peak+pos'] = R(it.patterson_iterate(Ic, known, valid, absent | ~use, N, a.G, 10, 'pos'))
        rows.append(r)
        print(f"{len(rows):3d} {sysn:12s} miss {r['miss']:.2f} R pos {r['pos']:.3f} peak {r['peak']:.3f} "
              f"(c0 {r['peak_c0']:.3f}) peak+pos {r['peak+pos']:.3f} npk {npk} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(rows, open(a.out, 'w'))
    g = collections.defaultdict(list)
    for r in rows: g[r['system']].append(r); g['low' if r['system'] in ('triclinic', 'monoclinic') else 'high'].append(r)
    print('median R(I) on missing'); print(f"{'':13s} {'n':>4s} " + ' '.join(f'{m:>9s}' for m in names))
    for k in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'low', 'high']:
        if g[k]: print(f"{k:13s} {len(g[k]):4d} " + ' '.join(f"{np.median([r[m] for r in g[k]]):9.3f}" for m in names))


if __name__ == '__main__':
    main()

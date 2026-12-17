"""Patterson-side constraints for intensity completion (no AI).  Works on E^2 = I / Wexp.

Each cycle: P = FT(E^2) on a G^3 grid -> real-space operation -> E^2' = FT^-1 -> E^2'>=0, absences 0,
measured fixed.  Start: missing E^2 = 1 (Wilson expectation).
  pos      : P <- max(P, 0)                                     (current baseline)
  smooth   : P <- gaussian(max(P,0), sigma)                     (continuity; expected to only damp)
  pflip    : P <- -P where P < k*std(P)  (charge flipping applied to the Patterson)
  square   : P <- max(P,0)^2, then E^2' rescaled per resolution shell to the measured E^2 (Sayre-type
             atomicity: the Patterson of point-like atoms is ~ proportional to its own square)
usage: python patt_variants.py SHARD_DIR OUT.json [--per-system 40] [--iters 50]
"""
import sys, os, json, argparse, collections, time
import numpy as np
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, intensity as it


def to_grid(A, N, G):
    out = np.zeros((G,) * 3); r = np.arange(-N, N + 1) % G; out[np.ix_(r, r, r)] = A; return out


def from_grid(P, N):
    r = np.arange(-N, N + 1) % P.shape[0]; return P[np.ix_(r, r, r)]


def iterate(E2k, known, use, s, N, mode, iters=50, G=32, sigma=0.7, kflip=0.2, nshell=8, start_given=False):
    E = E2k.copy() if start_given else np.where(known, E2k, 1.0) * use
    shells = np.digitize(s, np.quantile(s[use], np.linspace(0, 1, nshell + 1)[1:-1]))
    for _ in range(iters):
        P = np.fft.fftn(to_grid(E, N, G)).real
        if mode == 'pos':
            P = np.maximum(P, 0)
        elif mode == 'smooth':
            P = gaussian_filter(np.maximum(P, 0), sigma, mode='wrap')
        elif mode == 'pflip':
            Q = P.copy(); Q[0, 0, 0] = 0
            d = kflip * Q.std(); P = np.where(P < d, -P, P)
        elif mode == 'square':
            P = np.maximum(P, 0) ** 2
        En = from_grid(np.fft.ifftn(P).real, N)
        if mode == 'square':   # shell-wise rescale to the measured data
            for b in range(nshell):
                m = known & use & (shells == b); mm = use & (shells == b)
                if m.sum() > 3 and En[m].sum() > 0: En[mm] *= E2k[m].sum() / En[m].sum()
        En = np.maximum(En, 0) * use
        En[known & use] = E2k[known & use]
        E = En
    return E


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('d'); ap.add_argument('out')
    ap.add_argument('--per-system', type=int, default=40); ap.add_argument('--iters', type=int, default=50)
    ap.add_argument('--modes', default='pos,smooth,pflip,square'); ap.add_argument('--systems', default='')
    a = ap.parse_args()
    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
    masks = np.load(os.path.join(a.d, f'masks_K4_a35_wl0.4959_n{len(D["id"])}.npy'))
    kB = np.load(os.path.join(a.d, 'kB_K4.npy'))
    keep = train.quality_filter(D, N) & Wz['ok']
    perm = np.random.default_rng(0).permutation(np.nonzero(keep)[0]); te = perm[:len(perm) // 20]
    ds = ti.DSI(D, Wz, masks, te, N, False, kB=kB)
    modes = a.modes.split(','); cnt = collections.Counter(); rows = []; t0 = time.time()
    for i in te:
        sysn = train.crystal_system(int(D['sg'][i]))
        if cnt[sysn] >= a.per_system or (a.systems and sysn not in a.systems.split(',')): continue
        x, y, known, use, cond, sg, I, Wexp = ds.item(i, 0)
        miss = use & ~known
        if miss.sum() == 0 or I[miss].sum() <= 0: continue
        cnt[sysn] += 1
        r = dict(system=sysn, miss=float(miss.sum() / use.sum()))
        I_w = np.where(known, I, Wexp) * use
        for m in modes:
            if m == 'mem':
                Ip = it.mem_patterson(I, known, use, abs(D['F'][i][N, N, N]) ** 2, N, iters=1500, sig_rel=0.003, sig_abs=0.0015)
                r[m] = float(np.abs(Ip[miss] - I[miss]).sum() / I[miss].sum()); continue
            if m.endswith('_E'):
                Ip = iterate(y.astype(np.float64), known, use, x[3].astype(np.float64), N, m[:-2], a.iters) * Wexp
            else:
                Ip = iterate(I_w, known, use, x[3].astype(np.float64), N, m, a.iters, G=48, start_given=True)
            r[m] = float(np.abs(Ip[miss] - I[miss]).sum() / I[miss].sum())
        rows.append(r)
        if len(rows) % 40 == 0: print(len(rows), f'{time.time()-t0:.0f}s', flush=True)
    json.dump(rows, open(a.out, 'w'))
    g = collections.defaultdict(list)
    for r in rows: g[r['system']].append(r); g['low' if r['system'] in ('triclinic', 'monoclinic') else 'high'].append(r)
    print('median R(I) on missing'); print(f"{'':13s} {'n':>4s} " + ' '.join(f'{m:>8s}' for m in modes))
    for k in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'low', 'high']:
        if g[k]: print(f"{k:13s} {len(g[k]):4d} " + ' '.join(f"{np.median([r[m] for r in g[k]]):8.3f}" for m in modes))


if __name__ == '__main__':
    main()

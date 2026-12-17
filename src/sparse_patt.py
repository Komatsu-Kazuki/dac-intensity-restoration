"""Sparse-modelling Patterson completion.

Idea: in the normalized (E^2) Patterson most of the cell is ~0; truncation at |h|<=8 adds Gibbs ripples.
Model the E^2 Patterson as a non-negative, SPARSE set of delta peaks and fit only the measured E^2:
    E2_model(h) = sum_u w_u cos(2 pi h.u),   w >= 0
    minimize 0.5 * sum_known (E2_model - E2)^2 + lam * sum_{u != 0} w_u      (non-negative lasso, FISTA)
Variants
  grid : w on a full G^3 grid (positions free; FFT operator)
  peak : w only on the peaks detected in the positivity-completed Patterson (= current peak model + L1 instead of NNLS)
  peak0: the current peak model (NNLS, lam = 0) in E^2 space, for reference
lam = c * max|A^T y|  (c given by --lams).  The h=0 term is not fitted (unknown), the origin delta is not penalized.
Missing intensities: I = Wexp * E2_model (clipped >= 0).
Metrics: missing-region R(I) and CC of the sharpened (E^2-1, origin removed) Patterson with the full one.
usage: python sparse_patt.py SHARD_DIR OUT.json [--wl 0.7107] [--per-low 15] [--per-high 6] [--G 64] [--lams 0.003,0.01,0.03]
"""
import sys, os, json, argparse, collections, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, intensity as it, xtal
from patt_peaks import find_peaks


def fista(Aop, ATop, y, shape, lam, pen, L, iters=400, w0=None):
    w = np.zeros(shape) if w0 is None else w0.copy(); z = w.copy(); t = 1.0
    for _ in range(iters):
        g = ATop(Aop(z) - y)
        wn = np.maximum(z - (g + lam * pen) / L, 0)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    return w


def grid_ops(fit, N, G):
    r = np.arange(-N, N + 1) % G
    def A(w):                       # E2_model(h) = sum_u w_u exp(+2 pi i h.u/G)  (w real & centrosymmetric -> cos)
        return np.fft.ifftn(w).real[np.ix_(r, r, r)][fit] * G ** 3
    def AT(res):
        C = np.zeros((G,) * 3); cube = np.zeros((2 * N + 1,) * 3); cube[fit] = res
        np.add.at(C, np.ix_(r, r, r), cube)
        return np.fft.fftn(C).real
    return A, AT


def sparse_fill(E2t, known, use, N, G=64, c=0.03, iters=400, prior=None, alpha=0.0):
    """grid sparse model fitted to the known E^2 (h != 0); returns the model E^2 on the whole cube (clipped >= 0).
    prior/alpha: optional E^2 prediction (e.g. AI) for the missing reflections, used as extra data with weight alpha (<= 1)."""
    fit = (known & use).copy(); fit[N, N, N] = False
    if prior is not None and alpha > 0:
        fit2 = use.copy(); fit2[N, N, N] = False
        y = np.where(known, E2t, prior)[fit2]; wt = np.where(known, 1.0, alpha)[fit2]; fit = fit2
    else:
        y = E2t[fit]; wt = None
    A, AT = grid_ops(fit, N, G); pen = np.ones((G,) * 3); pen[0, 0, 0] = 0
    lmax = np.abs(AT(y if wt is None else wt * y)).ravel()[1:].max()
    Aw = A if wt is None else (lambda w: np.sqrt(wt) * A(w))
    ATw = AT if wt is None else (lambda v: AT(np.sqrt(wt) * v))
    yw = y if wt is None else np.sqrt(wt) * y
    w = fista(Aw, ATw, yw, (G,) * 3, c * lmax, pen, float(G ** 3), iters)
    r = np.arange(-N, N + 1) % G
    return np.maximum((np.fft.ifftn(w).real * G ** 3)[np.ix_(r, r, r)], 0) * use


def sharp_patt(E2, use, N, G=32):
    P = it.patterson(np.where(use, E2 - 1, 0.0), N, G); return P - P.mean()


def cc(a, b):
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean(); return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('d'); ap.add_argument('out')
    ap.add_argument('--wl', type=float, default=0.7107); ap.add_argument('--per-low', type=int, default=15)
    ap.add_argument('--per-high', type=int, default=6); ap.add_argument('--G', type=int, default=64)
    ap.add_argument('--lams', default='0.003,0.01,0.03'); ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--maxpk', type=int, default=1500); ap.add_argument('--systems', default=''); ap.add_argument('--epsfix', action='store_true', help='fit I/(Wexp/eps) = eps*E^2 (point-atom Patterson incl. epsilon)')
    ap.add_argument('--norm', default='E', help="'E' (normalized, default) or 'none' (raw |F|^2 with one global scale)")
    ap.add_argument('--gridonly', action='store_true')
    a = ap.parse_args()
    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
    wf = train.wl_files(a.d, len(D['id']), a.wl)
    masks = np.load(wf['masks']); kB = np.load(wf['kB'])
    keep = train.quality_filter(D, N) & Wz['ok']
    perm = np.random.default_rng(0).permutation(np.nonzero(keep)[0]); te = perm[:len(perm) // 20]
    ds = ti.DSI(D, Wz, masks, te, N, False, kB=kB); hkl = xtal.hkl_cube(N).astype(float)
    lams = [float(v) for v in a.lams.split(',')]
    cnt = collections.Counter(); rows = []; t0 = time.time()
    for i in te:
        sysn = train.crystal_system(int(D['sg'][i])); low = sysn in ('triclinic', 'monoclinic')
        if cnt[sysn] >= (a.per_low if low else a.per_high) or (a.systems and sysn not in a.systems.split(',')): continue
        x, E2t, known, use, cond, sg, I, Wexp = ds.item(i, 0)
        E2t = E2t.astype(float); miss = use & ~known
        Wexp0 = Wexp
        if a.norm == 'none':      # unnormalized: fit raw intensities (one global scale so that <I_known> = 1)
            sc = float(I[known & use].mean()); E2t = np.where(use, I / sc, 0.0); Wexp = np.where(use, sc, 0.0) + 0 * Wexp
        elif a.epsfix:
            _, eps = it.absent_and_eps(str(D['hall'][i]), N)
            E2t = E2t * eps; Wexp = Wexp / eps
        if miss.sum() == 0 or I[miss].sum() <= 0: continue
        cnt[sysn] += 1
        valid = D['valid'][i]; absent = valid & ~use
        fit = known & use; fit[N, N, N] = False
        y = E2t[fit]
        R = lambda E2m: float(np.abs(np.maximum(E2m[miss], 0) * Wexp[miss] - I[miss]).sum() / I[miss].sum())
        En = np.where(use & (Wexp0 > 0), I / np.maximum(Wexp0, 1e-12), 0.0)          # normalized E^2 for the Patterson CC
        Pfull = sharp_patt(En, use, N)
        PC = lambda E2m: cc(sharp_patt(np.where(known, En, np.maximum(E2m, 0) * Wexp / np.maximum(Wexp0, 1e-12)), use, N), Pfull)
        r = dict(id=str(D['id'][i]), system=sysn, miss=float(miss.sum() / use.sum()))
        r['R:zero'] = R(np.zeros_like(E2t)); r['P:zero'] = cc(sharp_patt(np.where(known, En, 1.0), use, N), Pfull)
        # positivity baseline (intensity space, as before)
        I_w = np.where(known, I, Wexp0) * use
        I_pos = it.patterson_iterate(I_w, known, valid, absent | ~use, N, 48, 30, 'pos')
        E2pos = np.where(Wexp > 0, I_pos / np.maximum(Wexp, 1e-12), 0)
        r['R:pos'] = R(E2pos); r['P:pos'] = PC(E2pos)
        # --- peak-position variants (positions from the positivity Patterson, E^2 space)
        if not a.gridonly:
            u, _ = find_peaks(np.maximum(it.patterson(np.where(use, E2pos, 0), N, 48), 0), a.maxpk)
            u = np.vstack([np.zeros((1, 3)), u[np.linalg.norm(u - np.round(u), axis=1) > 1e-6]])   # origin first, unpenalized
            Hf = hkl[fit.ravel()] if False else hkl.reshape(-1, 3)[fit.ravel()]
            Hu = hkl.reshape(-1, 3)[use.ravel()]
            M = np.cos(2 * np.pi * Hf @ u.T); Mu = np.cos(2 * np.pi * Hu @ u.T)
            Lp = np.linalg.norm(M, 2) ** 2; pen = np.ones(len(u)); pen[0] = 0
            lmax_p = np.abs(M.T @ y)[1:].max()
            def peak_E2(lam):
                w = fista(lambda w: M @ w, lambda v: M.T @ v, y, len(u), lam * lmax_p, pen, Lp, a.iters)
                out = np.zeros_like(E2t); out[use] = Mu @ w; return out, int((w[1:] > 1e-8).sum())
            E2p0, n0 = peak_E2(0.0); r['R:peak0'] = R(E2p0); r['P:peak0'] = PC(E2p0); r['n:peak0'] = n0; r['npk'] = len(u)
            for c in lams:
                E2p, nn = peak_E2(c); r[f'R:peakL1_{c:g}'] = R(E2p); r[f'P:peakL1_{c:g}'] = PC(E2p); r[f'n:peakL1_{c:g}'] = nn
        # --- grid variant (positions free)
        G = a.G; A, AT = grid_ops(fit, N, G)
        peng = np.ones((G,) * 3); peng[0, 0, 0] = 0
        Lg = float(G ** 3 * 1.0)   # ||A||^2 <= G^3 (|A| = G^3 * ifftn restricted)
        lmax_g = np.abs(AT(y)).ravel()[1:].max()
        for c in lams:
            w = fista(A, AT, y, (G,) * 3, c * lmax_g, peng, Lg, a.iters)
            full = np.zeros_like(E2t); full[use] = (np.fft.ifftn(w).real * G ** 3)[np.ix_(*(np.arange(-N, N + 1) % G,) * 3)][use]
            r[f'R:grid_{c:g}'] = R(full); r[f'P:grid_{c:g}'] = PC(full); r[f'n:grid_{c:g}'] = int((w > 1e-6 * w.max()).sum())
            r[f'fit:grid_{c:g}'] = float(np.abs(A(w) - y).sum() / np.abs(y).sum())
        rows.append(r)
        best = lambda k: min((v, kk) for kk, v in r.items() if kk.startswith(k))
        print(f"{len(rows):3d} {sysn:12s} miss {r['miss']:.2f} " + ' '.join(f"{k[2:]} {v:.3f}" for k, v in r.items() if k.startswith('R:')) + f" ({time.time()-t0:.0f}s)", flush=True)
        json.dump(rows, open(a.out, 'w'))
    keys = [k for k in rows[0] if k.startswith('R:')]
    g = collections.defaultdict(list)
    for r in rows: g[r['system']].append(r); g['low' if r['system'] in ('triclinic', 'monoclinic') else 'high'].append(r)
    for pre in ['R:', 'P:']:
        ks = [k.replace('R:', pre) for k in keys]
        print('median ' + ('R(I) on missing' if pre == 'R:' else 'sharpened Patterson CC'))
        print(f"{'':13s} {'n':>3s} " + ' '.join(f'{k[2:]:>11s}' for k in ks))
        for s in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'low', 'high']:
            if g[s]: print(f"{s:13s} {len(g[s]):3d} " + ' '.join(f"{np.median([r[k] for r in g[s]]):11.3f}" for k in ks))


if __name__ == '__main__':
    main()

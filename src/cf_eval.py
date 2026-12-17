"""Does the completed intensity data solve the structure?  Charge flipping (P1) evaluation.

For each test structure and DAC mask 0, intensities are prepared four ways:
  full     : true I on every reflection (upper bound)
  zero     : measured (Laue-expanded) reflections only; unmeasured amplitudes are left free in CF
  patt(W)  : missing filled by Wilson + Patterson positivity iteration
  unrolled : missing filled by the unrolled network (CPU model runs/u2 by default)
Charge flipping works on quasi-normalised amplitudes |E| = sqrt(I / Wexp) in P1 on a G^3 grid,
starting from random phases, several trials.  The result is compared with the true E-map
(true |E| with true phases) by the map CC maximised over all grid origin shifts and inversion.

usage: python cf_eval.py SHARD_DIR MODEL OUT.json CIF_DIR [--per-system 30] [--iters 400] [--trials 3]
"""
import sys, os, json, argparse, time, collections
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, train_unroll as tu, intensity as it, xtal
from eval_atoms import peaks, score


def to_grid(F, N, G):
    A = np.zeros((G,) * 3, np.complex128)
    r = np.arange(-N, N + 1) % G
    A[np.ix_(r, r, r)] = F
    return A


def from_grid(A, N, G):
    r = np.arange(-N, N + 1) % G
    return A[np.ix_(r, r, r)]


def best_cc(rho, ref, return_map=False):
    """max over origin shifts (and inversion) of the normalised cross-correlation.
    With return_map, also returns rho moved onto the reference origin/hand."""
    a = rho - rho.mean(); b = ref - ref.mean()
    na, nb = np.sqrt((a * a).sum()), np.sqrt((b * b).sum())
    fb = np.conj(np.fft.fftn(b))
    best, best_map = -1.0, None
    for x in (rho, np.roll(rho[::-1, ::-1, ::-1], 1, axis=(0, 1, 2))):
        cc = np.fft.ifftn(np.fft.fftn(x - x.mean()) * fb).real / (na * nb)
        if cc.max() > best:
            best = float(cc.max()); t = np.unravel_index(np.argmax(cc), cc.shape)
            best_map = np.roll(x, tuple(-int(v) for v in t), axis=(0, 1, 2))
    return (best, best_map) if return_map else best


def charge_flip(amp, obs, N, G, iters, trials, rng, k_delta=1.1, free=None, pred=None, release=0, w=1.0):
    """amp: |E| on the hkl cube; obs: where amplitudes are imposed; free: reflections allowed to evolve
    without an amplitude constraint (unmeasured inside the resolution limit); all others are zero.
    Returns the best map (by R_CF)."""
    Ag = to_grid(amp, N, G); Og = to_grid(obs.astype(float), N, G) > 0
    Fr = to_grid((free if free is not None else np.zeros_like(obs)).astype(float), N, G) > 0
    Fr[0, 0, 0] = True
    Pg = to_grid(pred, N, G) if pred is not None else None
    best, best_r = None, np.inf
    for _ in range(trials):
        ph = rng.uniform(0, 2 * np.pi, amp.shape)
        ph = 0.5 * (ph - ph[::-1, ::-1, ::-1])          # Friedel: phi(-h) = -phi(h)
        F = to_grid(amp * np.exp(1j * ph), N, G)
        for c in range(iters):
            rho = np.fft.ifftn(F).real
            d = k_delta * rho.std()
            rho = np.where(rho < d, -rho, rho)
            Fn = np.fft.fftn(rho)
            # impose observed amplitudes, keep new phases; unobserved: keep as is; F000 free
            F = np.where(Og, Ag * np.exp(1j * np.angle(Fn)), np.where(Fr, Fn, 0))
            if Pg is not None and c < release:   # soft / temporary amplitude target on the free reflections
                tgt = w * Pg + (1 - w) * np.abs(Fn)
                F = np.where(Fr & (Pg > 0), tgt * np.exp(1j * np.angle(Fn)), F)
        r = np.abs(np.abs(Fn[Og]) - Ag[Og]).sum() / Ag[Og].sum()
        if r < best_r: best, best_r = np.fft.ifftn(F).real, r
    return best, best_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('d'); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('cifdir')
    ap.add_argument('--K', type=int, default=5); ap.add_argument('--width', type=int, default=32)
    ap.add_argument('--per-system', type=int, default=30); ap.add_argument('--iters', type=int, default=600)
    ap.add_argument('--trials', type=int, default=2); ap.add_argument('--G', type=int, default=32)
    ap.add_argument('--kdelta', type=float, default=0.3); ap.add_argument('--systems', default='')
    ap.add_argument('--variants', default='full,zero,patt(W),unrolled')
    ap.add_argument('--pwidth', type=int, default=0); ap.add_argument('--laue', action='store_true')
    ap.add_argument('--peaks', action='store_true', help='compute the Patterson peak-model feature (5th input channel) on the fly')
    ap.add_argument('--masks', default='', help='mask file (n,1,bytes) e.g. masks_test_a45.npy; Wilson k,B refitted')
    ap.add_argument('--spG', type=int, default=64); ap.add_argument('--spc', type=float, default=0.03)
    ap.add_argument('--alphas', type=lambda v: [float(x) for x in v.split(',') if x], default=[]); ap.add_argument('--ronly', action='store_true'); ap.add_argument('--sparsefeat', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(4)
    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
    masks = np.load(os.path.join(a.d, f'masks_K4_a35_wl0.4959_n{len(D["id"])}.npy'))
    kB = np.load(os.path.join(a.d, 'kB_K4.npy'))
    keep = train.quality_filter(D, N) & Wz['ok']
    rng0 = np.random.default_rng(0); perm = rng0.permutation(np.nonzero(keep)[0]); te = perm[:len(perm) // 20]
    model = tu.Unrolled(N=N, K=a.K, w=32, base_w=a.width, pw=a.pwidth)
    if a.laue:
        import laue
        lid_np, perms = laue.laue_table(D['hall'], N); model.set_laue(perms)
    torch.set_num_threads(1)
    model.load_state_dict(torch.load(a.model, map_location='cpu')); model.eval()
    if a.masks:
        masks = np.load(os.path.join(a.d, a.masks)); kB = None
    ds = ti.DSI(D, Wz, masks, te, N, False, kB=kB)
    cnt = collections.Counter(); rows = []; rng = np.random.default_rng(1); t0 = time.time()
    for i in te:
        sysn = train.crystal_system(int(D['sg'][i]))
        if cnt[sysn] >= a.per_system or (a.systems and sysn not in a.systems.split(',')): continue
        x, y, known, use, cond, sg, I, Wexp = ds.item(i, 0)
        miss = use & ~known
        if miss.sum() == 0 or I[miss].sum() <= 0: continue
        cnt[sysn] += 1
        if a.peaks:
            import prep_peaks
            prep_peaks.G.update(D=D, N=N, hkl=xtal.hkl_cube(N).astype(float), ds=ds)
            x[4] = (np.expm1(prep_peaks.feature(i, 0).astype(np.float32) / 40.0) * use).astype(np.float32)
        spf = None
        if a.sparsefeat:   # 5th channel = sparse-Patterson completion (as prep_sparse.py, quantised the same way)
            import sparse_patt
            _, eps_f = it.absent_and_eps(str(D['hall'][i]), N); S_f = Wexp / np.maximum(eps_f, 1)
            E2f = np.where(use & (S_f > 0), I / np.maximum(S_f, 1e-12), 0.0)
            spf = sparse_patt.sparse_fill(E2f, known, use, N, 64, 0.01)
            E2c = np.nan_to_num(np.clip(np.where(known, I / np.maximum(Wexp, 1e-12), spf / np.maximum(eps_f, 1)) * use, 0, 50))
            x[4] = (np.expm1(np.round(40 * np.log1p(E2c)) / 40.0) * use).astype(np.float32)
        with torch.no_grad():
            eK = model(torch.from_numpy(x)[None], torch.from_numpy(cond)[None], torch.tensor([sg]),
                       return_all=True, lid=torch.tensor([int(lid_np[i])]) if a.laue else None)[-1][0].numpy()
        valid = D['valid'][i]; absent = valid & ~use
        I_w = np.where(known, I, Wexp); I_w[~use] = 0
        I_pw = it.patterson_iterate(I_w, known, valid, absent | ~use, N, 48, 30, 'pos') if 'patt(W)' in a.variants else I_w
        I_un = np.where(known, I, eK * Wexp); I_un[~use] = 0
        I_mem = it.mem_patterson(I, known, use, abs(D['F'][i][N, N, N]) ** 2, N, iters=1500, sig_rel=0.003,
                                 sig_abs=0.0015) if 'mem' in a.variants else I
        W = np.where(use, np.maximum(Wexp, 1e-12), 1.0)
        I_sp = I; combos = {}
        if 'sparse' in a.variants:
            import sparse_patt
            _, eps_sp = it.absent_and_eps(str(D['hall'][i]), N); S_sp = Wexp / np.maximum(eps_sp, 1)   # point-atom Patterson incl. epsilon
            E2k = np.where(use & (S_sp > 0), I / np.maximum(S_sp, 1e-12), 0.0)
            spv = spf if (a.sparsefeat and a.spG == 64 and a.spc == 0.01) else sparse_patt.sparse_fill(E2k, known, use, N, a.spG, a.spc)
            I_sp = np.where(known, I, spv * S_sp); I_sp[~use] = 0
            E2ai = I_un / np.maximum(S_sp, 1e-12)
            I_avg = np.where(known, I, 0.5 * (I_sp + I_un)); I_avg[~use] = 0
            for al in a.alphas:
                Ic = np.where(known, I, sparse_patt.sparse_fill(E2k, known, use, N, a.spG, a.spc, prior=E2ai, alpha=al) * S_sp); Ic[~use] = 0
                combos[f'aisp{al:g}'] = Ic
            combos['avg'] = I_avg
        Etrue = np.sqrt(np.clip(I / W, 0, 50)) * use
        ref = np.fft.ifftn(to_grid(Etrue * np.exp(1j * np.angle(D['F'][i])), N, a.G)).real
        r = dict(id=str(D['id'][i]), sg=sg, system=sysn, miss=float(miss.sum() / use.sum()))
        try:
            st = xtal.load_structure(os.path.join(a.cifdir, r['id'] + '.cif'))
            sites = st.get_all_unit_cell_sites()
            heavy = np.array([t.fract.tolist() for t in sites if t.element.name not in ('H', 'D')])
            allp = np.array([t.fract.tolist() for t in sites])
        except Exception:
            heavy = np.zeros((0, 3))
        # ifftn map is rho(-x): flip the reference atoms instead of the maps
        def atoms(m):
            if len(heavy) == 0: return float('nan')
            return score(st.cell, (-heavy) % 1, (-allp) % 1, peaks(m, len(heavy)), 0.5)[0]
        r['ref_atoms'] = atoms(ref)
        kn = known & use
        a_un = np.sqrt(np.clip(I_un / W, 0, 50)) * (use & ~kn)
        variants = {'full': (I, use, {}), 'zero': (I, kn, {}),
                    'patt(W)': (I_pw, use, {}), 'unrolled': (I_un, use, {}),
                    'mem': (I_mem, use, {}), 'sparse': (I_sp, use, {}),
                    **{k: (v, use, {}) for k, v in combos.items()},
                    'ai-init': (I, kn, dict(pred=a_un, release=a.iters // 3, w=1.0)),
                    'ai-weak': (I, kn, dict(pred=a_un, release=a.iters, w=0.3)),
                    'ai-weak-rel': (I, kn, dict(pred=a_un, release=2 * a.iters // 3, w=0.5))}
        for name in ([] if a.ronly else a.variants.split(',')):
            Iv, obs, kw = variants[name]
            amp = np.sqrt(np.clip(Iv / W, 0, 50)) * obs
            rho, rcf = charge_flip(amp, obs, N, a.G, a.iters, a.trials, rng, a.kdelta, free=use & ~obs, **kw)
            cc, m = best_cc(rho, ref, return_map=True)
            r[name] = cc; r[name + ':atoms'] = atoms(m); r[name + ':Rcf'] = float(abs(rcf))
            if not kw:   # (2) Fourier map with the true phases: how close to the full-data map
                mp = np.fft.ifftn(to_grid(amp * np.exp(1j * np.angle(D['F'][i])), N, a.G)).real
                r[name + ':map2'] = xtal.map_cc(mp, ref)
        miss_I = I[miss].sum()
        r['R:patt(W)'] = float(np.abs(I_pw[miss] - I[miss]).sum() / miss_I) if 'patt(W)' in a.variants else float('nan')
        r['R:unrolled'] = float(np.abs(I_un[miss] - I[miss]).sum() / miss_I)
        for k, v in combos.items(): r['R:' + k] = float(np.abs(v[miss] - I[miss]).sum() / miss_I)
        r['R:sparse'] = float(np.abs(I_sp[miss] - I[miss]).sum() / miss_I)
        r['R:mem'] = float(np.abs(I_mem[miss] - I[miss]).sum() / miss_I)
        rows.append(r)
        if a.ronly:
            print(f"{len(rows):3d} {sysn:12s} miss {r['miss']:.2f}  R " + ' '.join(f"{k[2:]} {v:.3f}" for k, v in r.items() if k.startswith('R:') and v == v), flush=True)
            json.dump(rows, open(a.out, 'w'), indent=1); continue
        print(f"{len(rows):3d} {sysn:12s} miss {r['miss']:.2f}  atoms " +
              ' '.join(f"{n} {r[n + ':atoms']:.2f}" for n in a.variants.split(',')) + f"  ({time.time()-t0:.0f}s)", flush=True)
        json.dump(rows, open(a.out, 'w'), indent=1)
    if a.ronly: return
    names = a.variants.split(',')
    g = collections.defaultdict(list)
    for r in rows: g[r['system']].append(r)
    g['ALL'] = rows
    for label, key, f in (('map CC with true E-map, median', '', np.median),
                          ('(2) true-phase Fourier map CC with full-data map, median', ':map2', np.median),
                          ('atoms found within 0.5 A, mean', ':atoms', np.nanmean),
                          ('fraction solved (>= 80% of atoms found)', ':atoms', lambda v: np.mean(np.array(v) >= 0.8))):
        print('\n' + label)
        print(f"{'system':13s} {'n':>4s} {'miss':>5s} " + ' '.join(f'{n:>11s}' for n in names))
        for k in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'ALL']:
            rs = g.get(k, [])
            if rs:
                print(f"{k:13s} {len(rs):4d} {np.mean([r['miss'] for r in rs]):5.2f} " +
                      ' '.join(f"{f([r[n + key] for r in rs]):11.3f}" for n in names))


if __name__ == '__main__':
    main()

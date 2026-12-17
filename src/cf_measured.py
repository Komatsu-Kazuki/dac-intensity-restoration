"""Stage 1 of the measured-data check: real ambient-pressure intensities (COD .hkl, Fo^2) with a simulated DAC mask.

For each test structure that has a COD .hkl file:
  * Fo^2 are Laue-expanded onto the hkl cube (|h|<=N, d>=0.8 A) and averaged over equivalents;
    reflections absent from the file stay unknown (they are 'missing' even in the full set).
  * one overall scale k (Fo^2 ~ k |Fcalc|^2) is fitted only to sanity-check the file (R_F2 <= --rmax);
    the network and CF see Fo^2 only (their Wilson scale is refitted from the measured part, as for simulated data).
  * the 35 deg DAC mask of cf_eval is applied: known = mask & measured.
  * variants full (all measured), zero, mem, unrolled are solved by charge flipping exactly as in cf_eval;
    the same structure with calculated intensities on the same measured reflection set (calc:full/zero/unrolled)
    is run alongside, so that calc vs measured differs only in the intensity values.
usage: python cf_measured.py SHARD_DIR MODEL OUT.json CIF_DIR HKL_DIR [--systems ...] [--limit 0]
"""
import sys, os, json, argparse, time, collections
import numpy as np, torch, gemmi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, train_unroll as tu, intensity as it, xtal, laue, prep_peaks
from cf_eval import to_grid, best_cc, charge_flip
from eval_atoms import peaks, score
from validate_hkl import read_hkl


def expand(hkl, fo2, hall, N, valid):
    ops = gemmi.symops_from_hall(hall)
    S = np.zeros(valid.shape); C = np.zeros(valid.shape)
    for op in ops.derive_symmorphic():
        R = np.array(op.rot) // op.DEN
        h2 = hkl @ R                      # h' = h R  (same as op.apply_to_hkl)
        for s in (1, -1):
            hh = s * h2
            ok = (np.abs(hh) <= N).all(1) & np.isfinite(fo2)
            ix = tuple((hh[ok] + N).T)
            np.add.at(S, ix, fo2[ok]); np.add.at(C, ix, 1)
    meas = (C > 0) & valid
    return np.where(meas, S / np.maximum(C, 1), 0.0), meas


def main():
    ap = argparse.ArgumentParser()
    for p in ('d', 'model', 'out', 'cifdir', 'hkldir'): ap.add_argument(p)
    ap.add_argument('--systems', default=''); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--masks', default='masks_test_a35.npy'); ap.add_argument('--rmax', type=float, default=0.35)
    ap.add_argument('--mincov', type=float, default=0.6)
    ap.add_argument('--sparsefeat', action='store_true', help='5th input = sparse-Patterson completion (models trained with prep_sparse.py)')
    ap.add_argument('--shard', default='', help='i/n: process only every n-th structure that has an hkl file, starting at i');
    ap.add_argument('--vcalc', default='full,zero,unrolled'); ap.add_argument('--vmeas', default='full,zero,mem,unrolled')
    ap.add_argument('--iters', type=int, default=600); ap.add_argument('--trials', type=int, default=2)
    a = ap.parse_args(); G = 32
    torch.set_num_threads(4)
    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
    masks = np.load(os.path.join(a.d, a.masks)).copy()
    keep = train.quality_filter(D, N) & Wz['ok']
    perm = np.random.default_rng(0).permutation(np.nonzero(keep)[0]); te = perm[:len(perm) // 20]
    lid_np, perms = laue.laue_table(D['hall'], N)
    model = tu.Unrolled(N=N, K=3, w=32, base_w=96, pw=16); model.set_laue(perms)
    torch.set_num_threads(1)
    model.load_state_dict(torch.load(a.model, map_location='cpu')); model.eval()
    ds = ti.DSI(D, Wz, masks, te, N, False)
    prep_peaks.G.update(D=D, N=N, hkl=xtal.hkl_cube(N).astype(float), ds=ds)
    rows, skipped = [], collections.Counter(); rng = np.random.default_rng(1); t0 = time.time()

    def run(i, tag, r, variants, ref_amp_obs, Ftrue_phase, heavy, allp, st, Itrue_mask):
        x, y, known, use, cond, sg, I, Wexp = ds.item(i, 0)
        spf = None
        if a.sparsefeat or 'sparse' in variants:
            import sparse_patt
            _, eps_f = it.absent_and_eps(str(D['hall'][i]), N); eps_f = np.maximum(eps_f, 1); S_f = Wexp / eps_f
            E2f = np.where(use & (S_f > 0), I / np.maximum(S_f, 1e-12), 0.0)
            spf = sparse_patt.sparse_fill(E2f, known, use, N, 64, 0.01)          # eps*E^2 model
        if a.sparsefeat:
            E2c = np.nan_to_num(np.clip(np.where(known, I / np.maximum(Wexp, 1e-12), spf / eps_f) * use, 0, 50))
            x[4] = (np.expm1(np.round(40 * np.log1p(E2c)) / 40.0) * use).astype(np.float32)
        else:
            x[4] = (np.expm1(prep_peaks.feature(i, 0).astype(np.float32) / 40.0) * use).astype(np.float32)
        with torch.no_grad():
            eK = model(torch.from_numpy(x)[None], torch.from_numpy(cond)[None], torch.tensor([sg]), return_all=True,
                       lid=torch.tensor([int(lid_np[i])]))[-1][0].numpy()
        W = np.where(use, np.maximum(Wexp, 1e-12), 1.0)
        tm = use & Itrue_mask                      # reflections with a known true value
        kn = known & use
        I_ai = np.where(known, I, eK * Wexp); I_ai[~use] = 0
        V = {'full': (I, tm), 'zero': (I, kn), 'unrolled': (I_ai, use)}
        if spf is not None:
            I_sp = np.where(known, I, spf * S_f); I_sp[~use] = 0; V['sparse'] = (I_sp, use)
        if 'mem' in variants:
            V['mem'] = (it.mem_patterson(I, kn, use, abs(D['F'][i][N, N, N]) ** 2, N, iters=1500,
                                         sig_rel=0.003, sig_abs=0.0015), use)
        Etrue = np.sqrt(np.clip(I / W, 0, 50)) * tm
        ref = np.fft.ifftn(to_grid(Etrue * np.exp(1j * Ftrue_phase), N, G)).real
        miss = use & ~known & tm
        r[tag + 'miss'] = float((use & ~known).sum() / use.sum())
        for nm in variants:
            Iv, obs = V[nm]
            amp = np.sqrt(np.clip(Iv / W, 0, 50)) * obs
            rho, _ = charge_flip(amp, obs, N, G, a.iters, a.trials, rng, 0.3, free=use & ~obs)
            cc, m = best_cc(rho, ref, return_map=True)
            r[tag + nm + ':atoms'] = score(st.cell, heavy, allp, peaks(m, len(heavy)), 0.5)[0]
            mp = np.fft.ifftn(to_grid(amp * np.exp(1j * Ftrue_phase), N, G)).real
            r[tag + nm + ':map2'] = xtal.map_cc(mp, ref)
            if nm in ('mem', 'unrolled', 'sparse') and I[miss].sum() > 0:
                r[tag + 'R:' + nm] = float(np.abs(Iv[miss] - I[miss]).sum() / I[miss].sum())

    nhk = -1
    for i in te:
        sid = str(D['id'][i]); sysn = train.crystal_system(int(D['sg'][i]))
        if a.systems and sysn not in a.systems.split(','): continue
        hp = os.path.join(a.hkldir, sid + '.hkl')
        if not os.path.exists(hp): continue
        if a.shard:
            si, sn = map(int, a.shard.split('/')); nhk += 1
            if nhk % sn != si: continue
        try:
            got = read_hkl(hp)
            if got is None: skipped['no refln loop'] += 1; continue
            hkl, fo2, sig = got
            valid = D['valid'][i]
            Iobs, meas = expand(hkl.astype(int), fo2.astype(float), str(D['hall'][i]), N, valid)
            Ic = np.abs(D['F'][i].astype(np.complex128)) ** 2
            m = meas.copy(); m[N, N, N] = False
            k = (Iobs[m] * Ic[m]).sum() / (Ic[m] ** 2).sum()
            rf2 = np.abs(Iobs[m] - k * Ic[m]).sum() / np.abs(Iobs[m]).sum()
            # F000 is known from the composition (number of electrons), as in the simulated data
            meas[N, N, N] = True; Iobs[N, N, N] = k * Ic[N, N, N]
            cov = meas.sum() / valid.sum()
            if not np.isfinite(rf2) or rf2 > a.rmax: skipped['R_F2 > rmax (setting/scale mismatch)'] += 1; continue
            if cov < a.mincov: skipped['coverage < mincov'] += 1; continue
            st = xtal.load_structure(os.path.join(a.cifdir, sid + '.cif'))
            sites = st.get_all_unit_cell_sites()
            heavy = (-np.array([t.fract.tolist() for t in sites if t.element.name not in ('H', 'D')])) % 1
            allp = (-np.array([t.fract.tolist() for t in sites])) % 1
        except Exception as e:
            skipped['error ' + type(e).__name__] += 1; continue
        r = dict(id=sid, system=sysn, R_F2=float(rf2), coverage=float(cov), n_obs=int(len(fo2)))
        ph = np.angle(D['F'][i]); F0, M0 = D['F'][i].copy(), masks[i, 0].copy()
        n3 = valid.size
        mk = np.unpackbits(M0)[:n3].astype(bool).reshape(valid.shape) & meas
        masks[i, 0] = np.packbits(np.concatenate([mk.ravel(), np.zeros(M0.size * 8 - n3, bool)]))
        try:
            # (1) calculated intensities on exactly the measured reflection set (same mask): isolates the effect of
            #     the measured values themselves (noise, absorption, extinction) from the coverage of the data set
            run(i, 'calc:', r, a.vcalc.split(','), None, ph, heavy, allp, st, meas)
            # (2) measured intensities: substitute Fo^2 (on the Fcalc scale), keep calc F000
            Fm = np.sqrt(np.clip(Iobs / k, 0, None)).astype(np.complex64); Fm[N, N, N] = F0[N, N, N]
            D['F'][i] = Fm
            run(i, '', r, a.vmeas.split(','), None, ph, heavy, allp, st, meas)
        finally:
            D['F'][i] = F0; masks[i, 0] = M0
        rows.append(r)
        print(f"{len(rows):3d} {sid} {sysn:12s} RF2 {rf2:.2f} cov {cov:.2f} miss {r['miss']:.2f} | " + ' '.join(f"{k} {v:.2f}" for k, v in r.items() if k.endswith(':atoms') or k.startswith('R:')) + f" ({time.time()-t0:.0f}s)", flush=True)
        json.dump(dict(rows=rows, skipped=skipped), open(a.out, 'w'), indent=1)
        if a.limit and len(rows) >= a.limit: break
    print('skipped', dict(skipped))
    g = collections.defaultdict(list)
    for r in rows: g['low' if r['system'] in ('triclinic', 'monoclinic') else 'mid/high'].append(r)
    g['ALL'] = rows
    cols = ['calc:' + v for v in a.vcalc.split(',')] + a.vmeas.split(',')
    for label, key, f in (('fraction solved (>=80% atoms)', ':atoms', lambda v: np.mean(np.array(v) >= 0.8)),
                          ('atoms found, mean', ':atoms', np.nanmean), ('(2) map CC, median', ':map2', np.median)):
        print('\n' + label); print(f"{'group':9s} {'n':>4s} " + ' '.join(f'{c:>13s}' for c in cols))
        for kk in ('low', 'mid/high', 'ALL'):
            rs = g.get(kk, [])
            if rs: print(f"{kk:9s} {len(rs):4d} " + ' '.join(f"{f([r[c + key] for r in rs]):13.3f}" for c in cols))
    for kk in ('low', 'mid/high', 'ALL'):
        rs = g.get(kk, [])
        if rs: print(kk, 'median R missing: calc AI', np.nanmedian([r.get('calc:R:unrolled', np.nan) for r in rs]),
                     'meas MEM', np.nanmedian([r.get('R:mem', np.nan) for r in rs]), 'meas AI', np.nanmedian([r.get('R:unrolled', np.nan) for r in rs]))


if __name__ == '__main__':
    main()

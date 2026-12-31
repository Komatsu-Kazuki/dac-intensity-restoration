"""Restoration pipeline for measured data.

Mirrors the evaluation path of the paper (src/train_int.DSI + src/cf_measured.py) for one data set:
  1. merge the HKLF 4 observations by the Laue group and expand them onto the index cube |h|,|k|,|l| <= N
     (N = 8, 12 or 16 by the cell edges for the final model, N = 8 for the earlier models)
     (d >= 0.8 A, as in training); F(000) from the composition;
  2. Wilson scale k and overall B fitted to the measured reflections, E^2 = I / (k eps sum f^2 exp(-2Bs^2));
  3. 5th input channel: sparse-Patterson pre-completion (final model) or Patterson peak model (earlier models);
  4. unrolled network (U-Net + 3 Patterson cycles, Laue symmetrised) -> E^2 of the unmeasured reflections;
  5. restored I = E^2 * k eps sum f^2 exp(-2Bs^2), on the scale of the measured data.
"""
import os, sys, hashlib, json, time
from dataclasses import dataclass, field
import numpy as np
import gemmi

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

DEFAULT_MODEL = os.path.join(os.path.dirname(_SRC), 'weights', 'final_grid16_sparse_input.pt')
PATT_GRID = {8: 32, 12: 48, 16: 64}      # Patterson grid of the network for each index cube N
D_TRAIN = 0.8      # resolution limit of the training data (A)

# known weight files (md5 of the state dict file) -> how they were trained
KNOWN_MODELS = {
    'd48b3db3db2dd61cc9315add15c61a56': dict(name='final_grid16_sparse_input (Mo Ka, sparse input, indices to 16; final model of the paper)', feature='sparse', laue=True, nmax=16),
    'c12250b451d5a6589ead4b9f0910875e': dict(name='final_moka_sparse_input (Mo Ka, sparse input, indices to 8; model of the preprint)', feature='sparse', laue=True),
    'b62afb2e45238d0859f6ccfc477910c9': dict(name='moka_peak_input (Mo Ka, peak-model input; w96_K3_dual_mo2)', feature='peak', laue=True),
    '05c09fe90f6ed2e0ca2e3f4ffb0ac235': dict(name='w96_K3_dual_mo (Mo Ka, peak-model input)', feature='peak', laue=True),
    '184e228b485f30635709fccad96ef96e': dict(name='lambda0.4959_peak_input (25 keV, peak-model input; w96_K3_dual)', feature='peak', laue=True),
    '15b19fea133147adda5a92fee8b1396c': dict(name='w96_K3_peaks (25 keV, peak-model input, no Laue symmetrisation)', feature='peak', laue=False),
}


@dataclass
class Options:
    feature: str = 'auto'          # 'auto' | 'sparse' | 'peak'
    laue: str = 'auto'             # 'auto' | 'on' | 'off'
    dmin_out: float = 0.0          # restore down to this d (A); 0 = max(0.8, resolution of the data)
    sigma_rel: float = 0.3         # sigma of a restored reflection = sigma_rel * I + sigma_abs
    sigma_abs: float = -1.0        # < 0: median sigma of the measured reflections
    batch_restored: int = 0        # batch number written for restored reflections (0 = none)
    include_measured: bool = True  # write the measured reflections too (unchanged)
    sparse_c: float = 0.01         # L1 strength of the sparse model (as in training)
    device: str = 'auto'
    f000: float = 0.0              # > 0: F(000) override (checks only); default = sum of f(0) of the composition


@dataclass
class Result:
    rows: list                     # (h, k, l, I, sigma, batch) to be written
    restored: list                 # (h, k, l, I, sigma, d) of the restored reflections only
    stats: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)     # network input/output on the grid (for checks)


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def model_profile(path):
    """Training settings of a weight file: known md5, else a sidecar <file>.json, else guesses from the weights."""
    import torch
    sd = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(sd, dict) or 'base.e1.c1.weight' not in sd:
        if isinstance(sd, dict) and 'model' in sd:      # a run_gpu checkpoint.pt
            sd = sd['model']
        else:
            raise ValueError('not a state dict of the unrolled network (train_unroll.Unrolled)')
    arch = dict(base_w=sd['base.e1.c1.weight'].shape[0], w=sd['refine.0.0.weight'].shape[0],
                K=len({k.split('.')[1] for k in sd if k.startswith('refine.')}),
                pw=sd['pnet.0.0.weight'].shape[0] if 'pnet.0.0.weight' in sd else 0)
    prof = dict(name=os.path.basename(path), feature=None, laue=None, nmax=8, source='guess')
    h = md5(path)
    if h in KNOWN_MODELS:
        prof.update(KNOWN_MODELS[h]); prof['source'] = 'known weights'
    side = os.path.splitext(path)[0] + '.json'
    if os.path.exists(side):
        try:
            j = json.load(open(side))
            for k in ('feature', 'laue', 'name', 'nmax'):
                if k in j: prof[k] = j[k]
            prof['source'] = os.path.basename(side)
        except Exception:
            pass
    if prof['feature'] is None:
        nm = os.path.basename(path).lower()
        prof['feature'] = 'peak' if 'peak' in nm else 'sparse'
    if prof['laue'] is None:
        prof['laue'] = arch['pw'] > 0
    prof.update(arch=arch, md5=h)
    return prof, sd


def sum_f2(comp, s2):
    out = np.zeros_like(s2)
    for el, n in comp.items():
        e = gemmi.Element(el)
        out += n * np.vectorize(e.it92.calculate_sf)(s2) ** 2
    return out


def f000(comp):
    return sum(n * gemmi.Element(el).it92.calculate_sf(0.0) for el, n in comp.items())


def d_of(cell, hkl):
    uc = gemmi.UnitCell(*cell)
    return np.array([uc.calculate_d(list(map(int, h))) if any(h) else np.inf for h in hkl])


def choose_N(cell, nmax):
    """smallest index cube that holds all reflections with d >= 0.8 A, up to nmax (as src/grid_data.choose_N)"""
    m = int(np.floor(max(cell[:3]) / D_TRAIN + 1e-9))
    return next((n for n in PATT_GRID if m <= n <= nmax), nmax)


def merge_to_cube(data, ops, valid):
    """Average Fo^2 over Laue equivalents (rotations of the space group and Friedel mates) on the index cube.
    Same as src/cf_measured.expand, with the GroupOps of the input file."""
    N = valid.shape[0] // 2
    S = np.zeros(valid.shape); C = np.zeros(valid.shape)
    fo2 = data.I.astype(float); hkl = data.hkl
    for op in ops.derive_symmorphic():
        R = np.array(op.rot) // op.DEN
        h2 = hkl @ R
        for s in (1, -1):
            hh = s * h2
            ok = (np.abs(hh) <= N).all(1) & np.isfinite(fo2)
            ix = tuple((hh[ok] + N).T)
            np.add.at(S, ix, fo2[ok]); np.add.at(C, ix, 1)
    meas = (C > 0) & valid
    return np.where(meas, S / np.maximum(C, 1), 0.0), meas


def peak_feature(I, known, use, Wexp, eps, s2, valid, hkl):
    """src/prep_peaks.feature for one data set (Patterson peak-model pre-completion, E^2)."""
    import intensity as it, patt_peaks as pp
    N = use.shape[0] // 2; G = PATT_GRID[N]
    kn = known & use; miss = use & ~known
    if kn.sum() < 10:
        return np.zeros(use.shape)
    absent = valid & ~use
    S = Wexp / np.maximum(eps, 1)
    Ic = it.patterson_iterate(np.where(known, I, Wexp) * use, known, valid, absent | ~use, N, G, 15, 'pos')
    mp = max(10, int(0.03 * kn.sum()))
    shellnorm = miss.sum() > 0.5 * use.sum()
    for c in range(3):
        try:
            Im, _ = pp.peak_model(Ic, kn, use, S, hkl, N, G, mp)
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
    return np.nan_to_num(np.clip(E2, 0, 50))


def sparse_feature(I, known, use, Wexp, eps, c):
    """sparse-Patterson pre-completion (as in src/cf_measured.py --sparsefeat), returned as E^2."""
    import sparse_patt
    N = use.shape[0] // 2
    eps_f = np.maximum(eps, 1); S_f = Wexp / eps_f
    E2f = np.where(use & (S_f > 0), I / np.maximum(S_f, 1e-12), 0.0)
    spf = sparse_patt.sparse_fill(E2f, known, use, N, 64, c)                    # eps * E^2 model
    return np.nan_to_num(np.clip(np.where(known, I / np.maximum(Wexp, 1e-12), spf / eps_f) * use, 0, 50))


def quantise(E2, use):
    """training features were stored as uint8 round(40*log1p(E^2)); apply the same rounding."""
    return (np.expm1(np.round(40 * np.log1p(E2)) / 40.0) * use).astype(np.float32)


def _laue_rots(ops):
    rots = {tuple((np.array(op.rot) // op.DEN).ravel()) for op in ops.derive_symmorphic()}
    rots |= {tuple(-np.array(r)) for r in rots}
    return [np.array(r).reshape(3, 3) for r in rots]


def n_unique(hkl, ops):
    """number of distinct Laue classes among the reflections hkl (M, 3)."""
    if len(hkl) == 0:
        return 0
    hkl = np.asarray(hkl, np.int64)
    keys = None
    for R in _laue_rots(ops):
        hh = hkl @ R
        k = (hh[:, 0] + 512) * 1048576 + (hh[:, 1] + 512) * 1024 + (hh[:, 2] + 512)
        keys = k if keys is None else np.maximum(keys, k)
    return int(len(np.unique(keys)))


def laue_expand(mask, ops):
    """positions of the cube equivalent (Laue group) to any True position."""
    N = mask.shape[0] // 2
    hkl = np.argwhere(mask) - N
    out = mask.copy()
    for R in _laue_rots(ops):
        hh = hkl @ R
        ok = (np.abs(hh) <= N).all(1)
        out[tuple((hh[ok] + N).T)] = True
    return out


def sphere_hkl(uc, dmin, gops):
    """all non-absent reflections h != 0 with d >= dmin."""
    lim = [int(np.floor(L / dmin)) for L in (uc.a, uc.b, uc.c)]
    H = np.stack(np.meshgrid(*[np.arange(-v, v + 1) for v in lim], indexing='ij'), -1).reshape(-1, 3)
    G = np.array(uc.frac.mat)                           # rows of B^T: |g| = |h @ frac|
    g = H @ G
    s = np.einsum('ij,ij->i', g, g)
    H = H[(s > 0) & (s <= 1.0 / dmin ** 2 + 1e-9)]
    # systematic absences (check one representative per Laue class only would be faster; data sets are small)
    ok = np.array([not gops.is_systematically_absent(list(map(int, h))) for h in H], bool) if len(H) < 400000 else np.ones(len(H), bool)
    return H[ok]


def restore(data, info, model_path, opt=None, log=print, progress=None):
    import torch
    import train_int as ti, train_unroll as tu, intensity as it, xtal, laue
    opt = opt or Options()
    prog = progress or (lambda f, msg='': None)
    t0 = time.time()
    st = {}
    cell = tuple(float(v) for v in info.cell)
    uc = gemmi.UnitCell(*cell)
    hall = info.hall
    sgnum = info.sg.number
    log(f'Space group {info.sg.xhm()} (No. {sgnum}), cell ' + ' '.join(f'{v:.4f}' for v in cell))
    log(f'Composition per unit cell: {info.formula_per_cell()}')

    # ---- model
    prog(0.02, 'loading model')
    prof, sd = model_profile(model_path)
    feature = prof['feature'] if opt.feature == 'auto' else opt.feature
    use_laue = prof['laue'] if opt.laue == 'auto' else (opt.laue == 'on')
    a = prof['arch']; N = choose_N(cell, prof['nmax'])
    log(f"Model: {prof['name']}  [{prof['source']}]  U-Net width {a['base_w']}, K={a['K']}, Patterson CNN width {a['pw']}")
    log(f"  5th input: {feature}{' (auto)' if opt.feature == 'auto' else ''};  Laue symmetrisation: {'on' if use_laue else 'off'}")
    log(f'  index grid: |h|,|k|,|l| <= {N}')
    dev = torch.device('cuda' if (opt.device in ('auto', 'cuda') and torch.cuda.is_available()) else 'cpu')
    model = tu.Unrolled(N=N, G=PATT_GRID[N], K=a['K'], w=a['w'], base_w=a['base_w'], pw=a['pw'])
    lid_np, perms = laue.laue_table([hall], N)
    if use_laue:
        model.set_laue(perms)
    sd = {k: v for k, v in sd.items() if k != 'lin'}          # index table, rebuilt for the chosen grid
    bad = model.load_state_dict(sd, strict=False)
    if set(bad.missing_keys) - {'lin'} or bad.unexpected_keys:
        raise ValueError(f'the weights do not match the network: {bad}')
    model.eval().to(dev)

    # ---- observations
    prog(0.08, 'merging reflections')
    d_obs = d_of(cell, data.hkl)
    st['n_obs'] = int(len(data.I)); st['d_min_data'] = float(d_obs.min())
    hkl = xtal.hkl_cube(N)
    hklf = hkl.reshape(-1, 3)
    s2 = it.stol2_grid(uc, N)
    dcube = np.where(s2 > 0, 0.5 / np.sqrt(np.maximum(s2, 1e-30)), np.inf)
    valid = dcube >= D_TRAIN
    absent, eps = it.absent_and_eps(hall, N)
    I, meas = merge_to_cube(data, info.ops, valid)
    W0 = eps * sum_f2(info.composition, s2)
    use = valid & ~absent & (W0 > 0)
    known = meas.copy(); known[N, N, N] = True
    # Systematically absent reflections are often not in the file. In training, the 'known' channel marks every
    # reflection inside the measured region, absent or not, so absent positions without data are marked known
    # when most of their non-absent neighbours are measured (the DAC wedge is a smooth region), then symmetrised.
    n_abs_added = 0
    cand = valid & absent & ~known
    if cand.any() and not (meas & absent).any():      # only when the file has no absent reflections at all
        from scipy.ndimage import convolve
        ker = np.ones((3, 3, 3))
        nk = convolve((known & use).astype(float), ker, mode='constant')
        nu = convolve(use.astype(float), ker, mode='constant')
        add = cand & (nu > 0) & (nk > 0.5 * nu)
        add = laue_expand(add, info.ops) & valid & absent
        n_abs_added = int((add & ~known).sum())
        known |= add
    m = known & use & (s2 > 0)
    if m.sum() < 30:
        raise ValueError(f'only {int(m.sum())} measured reflections fall on the |h|,|k|,|l|<={N}, d>=0.8 A grid '
                         '(wrong cell or setting?)')
    kk, B = ti.fit_kB(I, W0, s2, m)
    F0 = opt.f000 if opt.f000 > 0 else f000(info.composition)
    I[N, N, N] = kk * F0 ** 2                      # F(000) = number of electrons, on the scale of the data
    Wexp = kk * W0 * np.exp(-2 * B * s2)
    st.update(wilson_k=float(kk), wilson_B=float(B))
    log(f'Wilson fit to measured reflections: B = {B:.2f} A^2 (k = {kk:.4g})')

    # ---- Calculated R of the merged data against the Wilson expectation (sanity)
    dmin_out = opt.dmin_out if opt.dmin_out and opt.dmin_out > 0 else max(D_TRAIN, st['d_min_data'])
    dmin_out = max(dmin_out, D_TRAIN)
    st['d_min_out'] = float(dmin_out)
    if st['d_min_data'] < D_TRAIN - 1e-6:
        log(f"Note: the data extend to d = {st['d_min_data']:.3f} A; the model uses only d >= {D_TRAIN} A "
            f"(reflections beyond are kept as measured).")

    # ---- network input (as src/train_int.DSI.item)
    E2 = np.clip(np.where(use & (Wexp > 0), I / np.maximum(Wexp, 1e-12), 0.0), 0, 50)
    prog(0.15, f'{feature} pre-completion')
    tf = time.time()
    if feature == 'sparse':
        x4 = quantise(sparse_feature(I, known, use, Wexp, eps, opt.sparse_c), use)
    elif feature == 'peak':
        x4 = quantise(peak_feature(I, known, use, Wexp, eps, s2, valid, hkl.astype(float)), use)
    else:
        raise ValueError(f'unknown feature {feature}')
    log(f'{feature} pre-completion done ({time.time() - tf:.1f} s)')
    x = np.stack([E2 * known, known, use, np.sqrt(s2) * 2, x4]).astype(np.float32)
    cond = np.concatenate([np.array(cell[:3], np.float32) / 10.0, np.cos(np.radians(np.array(cell[3:], np.float32))),
                           [B / 10.0]]).astype(np.float32)
    prog(0.85, 'network')
    with torch.no_grad():
        outs = model(torch.from_numpy(x)[None].to(dev), torch.from_numpy(cond)[None].to(dev),
                     torch.tensor([sgnum]).to(dev), return_all=True,
                     lid=torch.tensor([0]).to(dev) if use_laue else None)
    eK = outs[-1][0].float().cpu().numpy()
    Ipred = eK * Wexp

    # ---- collect restored reflections: one per Laue class, unmeasured, d >= dmin_out
    prog(0.93, 'writing')
    miss = use & ~known & (dcube >= dmin_out - 1e-9)
    asu = gemmi.ReciprocalAsu(info.sg)
    gops = info.sg.operations()
    seen = {}
    for li in np.flatnonzero(miss.ravel()):
        h = tuple(int(v) for v in hklf[li])
        ha = tuple(asu.to_asu(list(h), gops)[0])
        if ha not in seen:
            seen[ha] = li
    sabs = opt.sigma_abs if opt.sigma_abs >= 0 else float(np.median(np.abs(data.sig[data.sig > 0]))) if (data.sig > 0).any() else 1.0
    restored = []
    for ha, li in sorted(seen.items(), key=lambda t: (-dcube.ravel()[t[1]], t[0])):
        Iv = float(max(Ipred.ravel()[li], 0.0))
        restored.append((ha[0], ha[1], ha[2], Iv, opt.sigma_rel * Iv + sabs, float(dcube.ravel()[li])))
    rows = []
    if opt.include_measured:
        rows += [(int(h[0]), int(h[1]), int(h[2]), float(i), float(s), int(b)) for h, i, s, b in
                 zip(data.hkl, data.I, data.sig, data.batch)]
    bres = opt.batch_restored
    if bres == 0 and opt.include_measured and (data.batch != 0).any():
        vals, cnt = np.unique(data.batch, return_counts=True); bres = int(vals[np.argmax(cnt)])
        log(f'The measured reflections carry batch numbers; restored reflections get batch {bres} (most common).')
    rows += [(h, k, l, Iv, sg, bres) for h, k, l, Iv, sg, _ in restored]

    # ---- completeness statistics (unique reflections, Laue class, d >= dmin_out)
    inres = use & (dcube >= dmin_out - 1e-9); inres[N, N, N] = False
    meas_u = n_unique(hklf[(inres & known).ravel()], info.ops)
    all_cube = n_unique(hklf[inres.ravel()], info.ops)
    tot_u = n_unique(sphere_hkl(uc, dmin_out, gops), info.ops)    # all unique reflections to dmin_out (beyond the grid too)
    st.update(index_limit=N, unique_measured_cube=meas_u, unique_cube=all_cube, unique_total=tot_u, n_restored=len(restored),
              miss_fraction=float(1 - meas_u / max(all_cube, 1)),
              completeness_before=float(meas_u / max(all_cube, 1)), completeness_after=float((meas_u + len(restored)) / max(all_cube, 1)),
              seconds=time.time() - t0, model=prof['name'], model_md5=prof['md5'], feature=feature, laue=use_laue,
              sigma_abs=sabs)
    log(f'Unique reflections (Laue class) with d >= {dmin_out:.3f} A on the model grid |h|,|k|,|l| <= {N}: '
        f'{all_cube}; measured {meas_u} ({100 * meas_u / max(all_cube, 1):.1f}%), restored {len(restored)}')
    if tot_u > all_cube:
        log(f'Note: {tot_u - all_cube} of {tot_u} unique reflections to d = {dmin_out:.3f} A lie outside the grid '
            f'|h|,|k|,|l| <= {N} (cell edges > {N * dmin_out:.1f} A); those are not restored.')
    log(f'Done in {time.time() - t0:.1f} s on {dev}.')
    prog(1.0, 'done')
    return Result(rows, restored, st, dict(x=x, cond=cond, sg=sgnum, Wexp=Wexp, eK=eK, known=known, use=use))


def write_outputs(res, out_path, log=print, info=None, data_path='', model_path=''):
    div = __import__('dac_restore.fileio', fromlist=['write_hklf4']).write_hklf4(out_path, res.rows)
    if div != 1.0:
        log(f'Intensities and sigmas divided by {div:g} to fit the F8.2 format of HKLF 4.')
    base = os.path.splitext(out_path)[0]
    with open(base + '_list.csv', 'w', newline='') as f:
        f.write('h,k,l,I_restored,sigma,d_A\n')
        for h, k, l, I, s, d in res.restored:
            f.write(f'{h},{k},{l},{I / div:.4f},{s / div:.4f},{d:.4f}\n')
    st = dict(res.stats); st.update(output=out_path, input_hkl=data_path, model_path=model_path, scale_divisor=div)
    if info is not None:
        st.update(cell=list(info.cell), space_group=info.sg.xhm(), sg_number=info.sg.number,
                  composition_per_cell=info.composition, structure_file=info.source)
    with open(base + '_report.json', 'w') as f:
        json.dump(st, f, indent=1, ensure_ascii=False)
    log(f'Wrote {out_path} ({len(res.rows)} reflections), {os.path.basename(base)}_list.csv (restored only) and _report.json')
    return div

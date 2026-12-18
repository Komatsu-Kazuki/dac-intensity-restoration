"""Check the application against the evaluation code of the paper on simulated DAC data.

For COD test structures (CIF with atoms):
  (a) training path: src/train_int.DSI + sparse feature exactly as src/cf_measured.py, network output on the grid;
  (b) application path: write an HKLF 4 file of the DAC-measured reflections (arbitrary scale) and a CIF / .ins
      with only cell, symmetry and composition, then run dac_restore.core.restore.
Reports the agreement of (a) and (b) and R(I) of the restored reflections against the true |F|^2.
usage: python check_against_training.py CIF_DIR MODEL.pt OUTDIR [--ids 1000008,...] [--wl 0.7107] [--alpha 35]
"""
import sys, os, argparse, json
import numpy as np, torch, gemmi
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from dac_restore import core, fileio                      # noqa: E402  (also puts ../src on sys.path)
import xtal, intensity as it, train_int as ti, train_unroll as tu, laue, sparse_patt   # noqa: E402

N = 8


def composition(s, true=True):
    """atoms per cell. true=False: the convention of src/prep_wilson (sum over get_all_unit_cell_sites with
    crystallographic occupancies), which undercounts atoms on special positions."""
    comp = {}
    if true:
        nops = len(s.spacegroup.operations())
        for t in s.sites:                   # occ is crystallographic after xtal.load_structure
            comp[t.element.name] = comp.get(t.element.name, 0) + round(t.occ * nops, 4)
    else:
        for t in s.get_all_unit_cell_sites():
            comp[t.element.name] = comp.get(t.element.name, 0) + t.occ
    return comp


def write_info_cif(path, s, comp):
    ops = s.spacegroup.operations()
    c = s.cell
    with open(path, 'w') as f:
        f.write('data_test\n')
        for k, v in zip(('a', 'b', 'c'), (c.a, c.b, c.c)): f.write(f'_cell_length_{k} {v:.5f}\n')
        for k, v in zip(('alpha', 'beta', 'gamma'), (c.alpha, c.beta, c.gamma)): f.write(f'_cell_angle_{k} {v:.4f}\n')
        f.write(f"_space_group_name_H-M_alt '{s.spacegroup.xhm()}'\n_cell_formula_units_Z 1\n")
        f.write("_chemical_formula_sum '" + ' '.join(f'{e}{n:g}' for e, n in comp.items()) + "'\n")
        f.write('_diffrn_radiation_wavelength 0.71073\nloop_\n_space_group_symop_operation_xyz\n')
        for op in ops: f.write(f"'{op.triplet()}'\n")
    return comp


def write_info_ins(path, s, comp):
    ops = s.spacegroup.operations(); c = s.cell
    cen = s.spacegroup.centring_type()
    latt = {'P': 1, 'I': 2, 'R': 3, 'F': 4, 'A': 5, 'B': 6, 'C': 7}[cen]
    has_inv = any(op.triplet() == '-x,-y,-z' for op in ops.sym_ops)
    sym = [op for op in ops.sym_ops if op.triplet() != 'x,y,z']
    if has_inv:
        sym = [op for op in sym if op.det_rot() > 0]
    else:
        latt = -latt
    els = list(comp)
    with open(path, 'w') as f:
        f.write(f'TITL test\nCELL 0.71073 {c.a:.5f} {c.b:.5f} {c.c:.5f} {c.alpha:.4f} {c.beta:.4f} {c.gamma:.4f}\n')
        f.write('ZERR 1 0.001 0.001 0.001 0.01 0.01 0.01\n' + f'LATT {latt}\n')
        for op in sym: f.write(f'SYMM {op.triplet().upper()}\n')
        f.write('SFAC ' + ' '.join(e.upper() for e in els) + '\nUNIT ' + ' '.join(f'{comp[e]:g}' for e in els) + '\nHKLF 4\nEND\n')


def training_path(model, s, known, use_laue, scale, kB=None):
    F, valid = xtal.compute_F_grid(s, N, 0.8)
    hall = s.spacegroup.hall
    s2 = it.stol2_grid(s.cell, N); absent, eps = it.absent_and_eps(hall, N)
    W = (eps * it.sum_f2(s, s2)).astype(np.float32)
    D = dict(F=F[None].astype(np.complex64), valid=valid[None], cell=np.array([[s.cell.a, s.cell.b, s.cell.c, s.cell.alpha, s.cell.beta, s.cell.gamma]], np.float32),
             sg=np.array([s.spacegroup.number]), hall=np.array([hall]), id=np.array(['x']))
    Wz = dict(W=W[None], absent=absent[None], s2=s2[None].astype(np.float32), ok=np.array([True]))
    n3 = (2 * N + 1) ** 3
    masks = np.packbits(np.concatenate([known.ravel(), np.zeros(((n3 + 7) // 8) * 8 - n3, bool)]))[None, None]
    ds = ti.DSI(D, Wz, masks, [0], N, False, kB=None if kB is None else np.array([[kB]], np.float64))
    x, y, kn, use, cond, sg, I, Wexp = ds.item(0, 0)
    _, eps_f = it.absent_and_eps(hall, N); eps_f = np.maximum(eps_f, 1); S_f = Wexp / eps_f
    E2f = np.where(use & (S_f > 0), I / np.maximum(S_f, 1e-12), 0.0)
    spf = sparse_patt.sparse_fill(E2f, kn, use, N, 64, 0.01)
    E2c = np.nan_to_num(np.clip(np.where(kn, I / np.maximum(Wexp, 1e-12), spf / eps_f) * use, 0, 50))
    x[4] = (np.expm1(np.round(40 * np.log1p(E2c)) / 40.0) * use).astype(np.float32)
    lid_np, perms = laue.laue_table([hall], N)
    with torch.no_grad():
        eK = model(torch.from_numpy(x)[None], torch.from_numpy(cond)[None], torch.tensor([sg]), return_all=True,
                   lid=torch.tensor([0]) if use_laue else None)[-1][0].numpy()
    return eK * Wexp * scale, I * scale, kn, use, valid


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cifdir'); ap.add_argument('model'); ap.add_argument('out')
    ap.add_argument('--ids', default=''); ap.add_argument('--wl', type=float, default=0.7107); ap.add_argument('--alpha', type=float, default=35)
    ap.add_argument("--dmin-meas", type=float, default=0.75); ap.add_argument("--noise", type=float, default=0.03)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ids = a.ids.split(',') if a.ids else sorted(f[:-4] for f in os.listdir(a.cifdir) if f.endswith('.cif'))
    prof, sd = core.model_profile(a.model)
    am = prof['arch']; model = tu.Unrolled(N=N, K=am['K'], w=am['w'], base_w=am['base_w'], pw=am['pw'])
    rng = np.random.default_rng(7); out = []
    for sid in ids:
        s = xtal.load_structure(os.path.join(a.cifdir, sid + '.cif'))
        if prof['laue']:
            model.set_laue(laue.laue_table([s.spacegroup.hall], N)[1])
        model.load_state_dict(sd); model.eval()
        U = xtal.random_rotation(rng)
        _, valid = xtal.compute_F_grid(s, N, 0.8)
        raw = xtal.dac_mask(s.cell, N, U, a.wl, a.alpha) & valid
        known = xtal.symmetry_known_fast(raw, s.spacegroup.hall, N) & valid
        Fg, _ = xtal.compute_F_grid(s, N, 0.8); Fg[N, N, N] = 0
        scale = rng.uniform(2e4, 9e4) / (np.abs(Fg) ** 2).max()      # strongest reflection ~ 2e4-9e4 counts
        Iai, Itrue, kn, use, valid = training_path(model, s, known, prof['laue'], scale)
        comp_tr = composition(s, False); comp_true = composition(s, True)
        write_info_cif(os.path.join(a.out, sid + '_train_conv.cif'), s, comp_tr)
        write_info_cif(os.path.join(a.out, sid + '_info.cif'), s, comp_true)
        write_info_ins(os.path.join(a.out, sid + '.ins'), s, comp_true)
        # (b1) only the measured reflections inside the model grid
        hkl = xtal.hkl_cube(N)[raw & ~np.all(xtal.hkl_cube(N) == 0, -1)]
        Ih = Itrue[tuple((hkl + N).T)]
        p1 = os.path.join(a.out, sid + '_grid.hkl')
        fileio.write_hklf4(p1, [(h[0], h[1], h[2], v, 0.02 * v + 0.01 * scale, 1) for h, v in zip(hkl, Ih)])
        # same without the systematically absent reflections (many data reduction programs omit them)
        ab = np.array([s.spacegroup.operations().is_systematically_absent(list(map(int, h))) for h in hkl], bool) if len(hkl) else np.zeros(0, bool)
        p1n = os.path.join(a.out, sid + '_grid_noabs.hkl')
        fileio.write_hklf4(p1n, [(h[0], h[1], h[2], v, 0.02 * v + 0.01 * scale, 1) for h, v in zip(hkl[~ab], Ih[~ab])])
        # (b2) realistic: all measured reflections to dmin_meas (indices beyond 8 too), 3% noise
        uc = s.cell; Nb = int(max(uc.a, uc.b, uc.c) / a.dmin_meas) + 1
        rawb = xtal.dac_mask(uc, Nb, U, a.wl, a.alpha)
        Hb = xtal.hkl_cube(Nb)[rawb]
        Hb = Hb[np.array([any(h) and uc.calculate_d(list(map(int, h))) >= a.dmin_meas for h in Hb], bool)]
        calc = gemmi.StructureFactorCalculatorX(uc)
        Fb = np.array([calc.calculate_sf_from_small_structure(s, list(map(int, h))) for h in Hb])
        ops = s.spacegroup.operations()
        keep = np.array([not ops.is_systematically_absent(list(map(int, h))) for h in Hb], bool)
        Ib = np.abs(Fb[keep]) ** 2 * scale
        noise = rng.normal(size=Ib.shape) * (a.noise * Ib + a.noise / 15 * Ib.mean())
        p2 = os.path.join(a.out, sid + '.hkl')
        fileio.write_hklf4(p2, [(h[0], h[1], h[2], v + e, 0.03 * v + 0.002 * Ib.mean(), 0) for h, v, e in zip(Hb[keep], Ib, noise)])
        r = dict(id=sid, sg=s.spacegroup.xhm(), system=s.spacegroup.crystal_system_str(), cell=[round(v, 3) for v in (uc.a, uc.b, uc.c)])
        miss = use & ~kn
        r['miss'] = float(miss.sum() / use.sum()); r['R_training_path'] = float(np.abs(Iai[miss] - Itrue[miss]).sum() / Itrue[miss].sum())
        f000 = float(np.sqrt(Itrue[N, N, N] / scale))
        runs = (('equiv', p1, sid + '_train_conv.cif', dict(f000=f000)),     # same input convention as training
                ('grid_cif', p1, sid + '_info.cif', {}), ('grid_ins', p1, sid + '.ins', {}),
                ('grid_noabs', p1n, sid + '_info.cif', {}),
                ('full_cif', p2, sid + '_info.cif', {}))
        for tag, hp, ip, kw in runs:
            info = fileio.read_crystal_info(os.path.join(a.out, ip)); data = fileio.read_hklf4(hp)
            res = core.restore(data, info, a.model, core.Options(dmin_out=0.8, **kw), log=lambda *x: None)
            if tag == 'equiv':
                # training data are on the absolute scale, so there E^2(000) = F000^2 / (k W0) with the fitted k;
                # the application assumes k_abs = 1. Reproduce the training value exactly for this check.
                k_abs = res.stats['wilson_k'] / scale
                res = core.restore(data, info, a.model, core.Options(dmin_out=0.8, f000=f000 / np.sqrt(k_abs)), log=lambda *x: None)
            pred = np.zeros_like(Itrue); got = np.zeros(Itrue.shape, bool)
            for h, k, l, Iv, sgm, d in res.restored:
                for R_ in core._laue_rots(info.ops):      # put the value on all Laue equivalents inside the grid
                    q = np.array([h, k, l]) @ R_
                    if np.all(np.abs(q) <= N):
                        pred[tuple(q + N)] = Iv; got[tuple(q + N)] = True
            mm = miss & got
            r[f'cover_{tag}'] = float(mm.sum() / max(miss.sum(), 1))
            r[f'R_{tag}'] = float(np.abs(pred[mm] - Itrue[mm]).sum() / Itrue[mm].sum()) if mm.any() else None
            if tag == 'equiv':
                # training path with the Wilson k, B of the application (the fit is sensitive to float32 rounding)
                Iai2 = training_path(model, s, known, prof['laue'], scale, kB=(res.stats['wilson_k'] / scale, res.stats['wilson_B']))[0]
                r['R_training_path_sameKB'] = float(np.abs(Iai2[miss] - Itrue[miss]).sum() / Itrue[miss].sum())
                r['maxreldiff_equiv'] = float(np.max(np.abs(pred[mm] - Iai2[mm])) / Iai2[miss].mean()) if mm.any() else 0.0
        print(json.dumps(r), flush=True); out.append(r)
    json.dump(out, open(os.path.join(a.out, 'check.json'), 'w'), indent=1); print('wrote', os.path.join(a.out, 'check.json'))


if __name__ == '__main__':
    main()

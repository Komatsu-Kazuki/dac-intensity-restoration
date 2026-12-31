"""Atom recovery: can the true (non-H) atoms be found as peaks of the electron-density map?

For each test structure three maps are compared, all from the same hkl cube:
  full : all reflections (upper bound at this resolution / grid)
  sym  : DAC-measured + Friedel/space-group equivalents, missing set to 0
  ai   : sym + model prediction for the still-missing reflections
Peaks = periodic local maxima of rho, top n_atoms (non-H sites in the unit cell).
An atom is recovered if a picked peak lies within `tol` Angstrom (periodic, Cartesian).
The origin is fixed by the measured reflections, so no origin search is needed.

usage: python eval_atoms.py SHARD_DIR RUN_DIR CIF_DIR [--tol 0.5] [--grid 48] [--n 0]
"""
import sys, os, json, argparse, collections
import numpy as np, torch, gemmi
from scipy.ndimage import maximum_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtal, train


def peaks(rho, n):
    mx = maximum_filter(rho, size=3, mode='wrap')
    idx = np.argwhere((rho == mx) & (rho > 0))
    vals = rho[tuple(idx.T)]
    order = np.argsort(-vals)[:n]
    return idx[order] / np.array(rho.shape)


def periodic_dist(cell, a, b):
    """min Cartesian distance between fractional points a (n,3) and b (m,3) under lattice translations."""
    M = np.array(cell.orth.mat)
    d = a[:, None, :] - b[None, :, :]
    d -= np.round(d)
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    dd = d[:, :, None, :] + shifts[None, None]
    return np.linalg.norm(dd @ M.T, axis=-1).min(-1)


def score(cell, true_heavy, true_all, pk, tol):
    if len(pk) == 0:
        return 0.0, 0
    dist = periodic_dist(cell, true_heavy, pk)
    rec = float((dist.min(1) <= tol).mean())
    dist_all = periodic_dist(cell, true_all, pk)
    false = int((dist_all.min(0) > tol).sum())
    return rec, false


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('d'); ap.add_argument('run'); ap.add_argument('cifdir')
    ap.add_argument('--tol', type=float, default=0.5); ap.add_argument('--grid', type=int, default=48)
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--width', type=int, default=32)
    a = ap.parse_args()
    D = train.load_shards(a.d)
    N = (D['F'].shape[1] - 1) // 2
    masks = np.load(os.path.join(a.d, f'masks_K4_a35_wl0.4959_n{len(D["id"])}.npy'))
    ids = json.load(open(os.path.join(a.run, 'split.json')))['test_ids']
    pos = {s: i for i, s in enumerate(D['id'])}
    te = np.array([pos[s] for s in ids])
    if a.n: te = te[:a.n]
    model = train.UNet3D(w=a.width); model.load_state_dict(torch.load(os.path.join(a.run, 'model.pt'))); model.eval()
    loader = torch.utils.data.DataLoader(train.DS(D, masks, te, N, False), batch_size=32)
    rows = []
    with torch.no_grad():
        for x, y, known, valid, cond, sg, ii in loader:
            p = train.combine(model(x, cond, sg), x, known)
            for j in range(len(x)):
                i = int(ii[j]); sid = str(D['id'][i])
                try:
                    s = xtal.load_structure(os.path.join(a.cifdir, sid + '.cif'))
                except Exception:
                    continue
                sites = s.get_all_unit_cell_sites()
                heavy = np.array([[*t.fract.tolist()] for t in sites if t.element.name not in ('H', 'D')])
                allp = np.array([[*t.fract.tolist()] for t in sites])
                if len(heavy) == 0: continue
                v = valid[j].numpy(); kn = known[j].numpy()
                Ft = (y[j, 0] + 1j * y[j, 1]).numpy() * v
                Fp = (p[j, 0] + 1j * p[j, 1]).numpy() * v
                r = dict(id=sid, sg=int(sg[j]), n_heavy=len(heavy), miss=float((v & ~kn).sum() / v.sum()))
                for name, F in (('full', Ft), ('sym', Ft * kn), ('ai', Fp)):
                    rho = xtal.density(F, N, a.grid)
                    r[name], r[name + '_false'] = score(s.cell, heavy, allp, peaks(rho, len(heavy)), a.tol)
                rows.append(r)
    g = collections.defaultdict(list)
    for r in rows: g[train.crystal_system(r['sg'])].append(r)
    g['ALL'] = rows
    out = {}
    print(f"tol={a.tol} A  grid={a.grid}  n={len(rows)}")
    print(f"{'system':13s} {'n':>5s} {'full':>6s} {'sym':>6s} {'AI':>6s} | {'>=90%: full':>11s} {'sym':>5s} {'AI':>5s}")
    for k in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'ALL']:
        rs = g.get(k, [])
        if not rs: continue
        m = lambda key: float(np.mean([r[key] for r in rs]))
        f90 = lambda key: float(np.mean([r[key] >= 0.9 for r in rs]))
        out[k] = dict(n=len(rs), full=m('full'), sym=m('sym'), ai=m('ai'),
                      full90=f90('full'), sym90=f90('sym'), ai90=f90('ai'),
                      false_sym=m('sym_false'), false_ai=m('ai_false'))
        o = out[k]
        print(f"{k:13s} {o['n']:5d} {o['full']:6.3f} {o['sym']:6.3f} {o['ai']:6.3f} | {o['full90']:11.3f} {o['sym90']:5.3f} {o['ai90']:5.3f}")
    json.dump({'summary': out, 'rows': rows, 'tol': a.tol}, open(os.path.join(a.run, 'atom_recovery.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

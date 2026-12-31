"""Variable-size index cubes for the restoration network.

Each structure uses the smallest cube |h|,|k|,|l| <= N, N in (8, 12, 16), that holds all reflections with d >= 0.8 A
(N = 16 if none does).  Only half of reciprocal space (Friedel) and only valid reflections are stored:
  shard_XXXX.npz  per reflection: idx (position in the cube minus the centre), I = |F|^2, W0 = eps*sum f^2, eps, absent,
                  known (bit k = measured under DAC mask k, Laue-expanded)
                  per structure : id, sg, hall, cell, N, off (offsets), kB (Wilson k and B for each mask), split
usage: python grid_data.py LIST.csv OUT_DIR [--K 4] [--workers 4]      (LIST.csv: cod_id, path, seed, split)
"""
import sys, os, csv, argparse, time
import numpy as np, gemmi
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtal, train_int as ti

NS = (8, 12, 16)
DMIN, WL, ALPHA = 0.8, 0.7107, 35.0


def choose_N(cell):
    m = int(np.floor(max(cell[:3]) / DMIN + 1e-9))
    return next((n for n in NS if m <= n), NS[-1])


def stol2(cell, hkl):
    B = np.array(gemmi.UnitCell(*map(float, cell)).frac.mat.tolist())
    return ((hkl @ B) ** 2).sum(-1) / 4


def half_hkl(N):
    H = xtal.hkl_cube(N).reshape(-1, 3)
    return H[len(H) // 2:]            # origin first; Friedel mate of cube position p is n3 - 1 - p


def dac_measured(g, alpha=ALPHA, wl=WL, S=180):
    """xtal.dac_mask for a list of lab-frame reciprocal vectors (the result is the same for g and -g)."""
    gl = np.linalg.norm(g, axis=1); km = 1 / wl; ca = np.cos(np.radians(alpha))
    out = np.zeros(len(g), bool); sel = (gl > 0) & (gl < 2 * km); gs, gls = g[sel], gl[sel]; gh = gs / gls[:, None]
    tmp = np.where(np.abs(gh[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    u1 = np.cross(gh, tmp); u1 /= np.linalg.norm(u1, axis=1, keepdims=True); u2 = np.cross(gh, u1)
    t = np.linspace(0, 2 * np.pi, S, endpoint=False)
    uz = np.outer(u1[:, 2], np.cos(t)) + np.outer(u2[:, 2], np.sin(t))
    s = np.sqrt(km ** 2 - (gls / 2) ** 2)[:, None] * uz; z = gs[:, 2:3] / 2
    out[sel] = ((s - z >= ca * km) & (s + z >= ca * km)).any(1)
    return out | (gl == 0)


def sum_f2(st, s2):
    out = np.zeros_like(s2); cnt = {}
    for a in st.get_all_unit_cell_sites(): cnt[a.element.name] = cnt.get(a.element.name, 0.0) + a.occ
    for el, n in cnt.items():
        c = gemmi.Element(el).it92
        f = c.c + sum(a * np.exp(-b * s2) for a, b in zip(c.a, c.b)); out += n * f ** 2
    return out


def make(path, sid, seed, K, max_sites=400):
    st = xtal.load_structure(path); c = st.cell
    if st.spacegroup is None or not st.sites: raise ValueError('no symmetry or sites')
    if len(st.get_all_unit_cell_sites()) > max_sites: raise ValueError('too many sites')
    cell = np.array([c.a, c.b, c.c, c.alpha, c.beta, c.gamma]); N = choose_N(cell); hall = st.spacegroup.hall
    if cell[:3].min() < 2: raise ValueError('dummy cell')
    H = half_hkl(N); s2 = stol2(cell, H); v = s2 <= 1 / (4 * DMIN ** 2) + 1e-12
    idx = np.nonzero(v)[0]; H, s2 = H[v], s2[v]
    calc = gemmi.StructureFactorCalculatorX(c)
    I = np.array([abs(calc.calculate_sf_from_small_structure(st, h)) ** 2 for h in H.tolist()])
    ops = list(gemmi.find_spacegroup_by_ops(gemmi.symops_from_hall(hall)).operations())
    eps = np.zeros(len(H)); absent = np.zeros(len(H), bool); key = None
    for op in ops:
        R = np.array(op.rot) // op.DEN; hr = H @ R; same = (hr == H).all(1); eps += same
        ph = (H @ np.array(op.tran)) % op.DEN; absent |= same & (ph != 0)
        for s in (1, -1):
            k = ((s * hr + 64) @ np.array([16384, 128, 1])); key = k if key is None else np.maximum(key, k)
    eps[0] = 1
    W0 = eps * sum_f2(st, s2)
    _, cl = np.unique(key, return_inverse=True)
    B = np.array(c.frac.mat.tolist()); rng = np.random.default_rng(seed); known = np.zeros(len(H), np.uint8); kB = np.zeros((K, 2))
    use = ~absent & (W0 > 0)
    for k in range(K):
        U = xtal.random_rotation(rng); m = dac_measured(H @ B @ U.T)
        any_ = np.zeros(cl.max() + 1, bool); any_[cl[m]] = True; m = any_[cl]
        known |= (m.astype(np.uint8) << k)
        q = m & use & (s2 > 0); kB[k] = ti.fit_kB(np.r_[I, I], np.r_[W0, W0], np.r_[s2, s2], np.r_[q, q])
    # same quality filter as train.quality_filter
    p = np.sqrt(I[1:].mean()) if len(I) > 1 else 0
    if not np.isfinite(I).all() or 2 * (len(I) - 1) < 200 or p <= 1e-3 or np.sqrt(I[1:].max()) / p >= 50: raise ValueError('quality')
    return dict(id=sid, sg=st.spacegroup.number, hall=hall, cell=cell, N=N, idx=idx.astype(np.uint16), I=I.astype(np.float32),
                W0=W0.astype(np.float32), eps=eps.astype(np.uint8), absent=absent, known=known, kB=kB.astype(np.float32))


def _job(a):
    sid, path, seed, split, K = a
    try:
        r = make(path, sid, seed, K); r['split'] = split; return r
    except Exception as e:
        return dict(id=sid, err=f'{type(e).__name__}: {e}'[:80])


PER_REFL = ('idx', 'I', 'W0', 'eps', 'absent', 'known')


def save(rows, f):
    z = {k: np.concatenate([r[k] for r in rows]) for k in PER_REFL}
    z['off'] = np.r_[0, np.cumsum([len(r['idx']) for r in rows])]
    for k in ('id', 'sg', 'hall', 'N', 'split'): z[k] = np.array([r[k] for r in rows])
    z['cell'] = np.stack([r['cell'] for r in rows]); z['kB'] = np.stack([r['kB'] for r in rows])
    np.savez_compressed(f, **z)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('list'); ap.add_argument('out'); ap.add_argument('--K', type=int, default=4)
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--shard', type=int, default=2000); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); L = list(csv.DictReader(open(a.list))); t = time.time(); nerr = 0
    with Pool(a.workers) as p:
        for s in range(0, len(L), a.shard):
            f = os.path.join(a.out, f'shard_{s // a.shard:04d}.npz')
            if os.path.exists(f): continue
            rs = p.map(_job, [(r['cod_id'], r['path'], int(r['seed']), r['split'], a.K) for r in L[s:s + a.shard]], chunksize=16)
            ok = [r for r in rs if 'err' not in r]; nerr += len(rs) - len(ok); save(ok, f + '.tmp.npz'); os.replace(f + '.tmp.npz', f)
            print(f'{s + len(rs)}/{len(L)} dropped {nerr} {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()

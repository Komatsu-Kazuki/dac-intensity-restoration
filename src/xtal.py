"""Core utilities for the missing-diffraction-data completion PoC.

- compute_F_grid: complex structure factors F(hkl) on a fixed index cube |h|,|k|,|l| <= N
- dac_mask: reflections reachable in a diamond-anvil-cell geometry for a given crystal orientation
- symmetry_fill: classical baseline that fills missing reflections from Friedel / space-group equivalents
- density: real-space electron density from an F grid (inverse FFT), for map correlation

Conventions: arrays are indexed [h+N, k+N, l+N]. X-ray, independent-atom model, no anomalous
scattering (so Friedel's law F(-h) = conj F(h) holds).
"""
import numpy as np
import gemmi


def load_structure(path):
    s = gemmi.read_small_structure(str(path))
    s.setup_cell_images()
    # CIF occupancies are chemical; gemmi's SF calculator sums over all symops,
    # so sites on special positions must carry crystallographic occupancy.
    s.change_occupancies_to_crystallographic()
    return s


def hkl_cube(N):
    r = np.arange(-N, N + 1)
    H, K, L = np.meshgrid(r, r, r, indexing="ij")
    return np.stack([H, K, L], axis=-1)  # (2N+1)^3 x 3


def d_spacing_grid(cell, N):
    hkl = hkl_cube(N).reshape(-1, 3)
    d = np.array([cell.calculate_d(list(map(int, x))) if any(x) else np.inf for x in hkl])
    return d.reshape((2 * N + 1,) * 3)


def compute_F_grid(s, N, dmin=None):
    """Complex F on the index cube. Reflections with d < dmin are set to 0 and flagged False in `valid`."""
    calc = gemmi.StructureFactorCalculatorX(s.cell)
    hkl = hkl_cube(N).reshape(-1, 3)
    F = np.array([calc.calculate_sf_from_small_structure(s, list(map(int, x))) for x in hkl],
                 dtype=np.complex128).reshape((2 * N + 1,) * 3)
    valid = np.ones(F.shape, bool)
    if dmin is not None:
        valid &= d_spacing_grid(s.cell, N) >= dmin
    F[~valid] = 0
    return F, valid


def reciprocal_vectors(cell, N):
    """Cartesian reciprocal-lattice vectors g = B h (1/Angstrom) for the index cube."""
    B = np.array(cell.frac.mat).T  # columns: a*, b*, c* in Cartesian (gemmi orth convention)
    hkl = hkl_cube(N).reshape(-1, 3).astype(float)
    return (hkl @ B.T).reshape((2 * N + 1,) * 3 + (3,))


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([
        [a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
        [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
        [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def dac_mask(cell, N, U, wavelength=0.4959, half_angle_deg=35.0, n_samples=180):
    """True where reflection h can be measured in transmission through a DAC.

    Model: the DAC axis n is fixed in the lab (z). The crystal (orientation U) may be rotated
    freely as long as both the incident and diffracted beams stay inside the cone of half-angle
    alpha around n (enter through one anvil, exit through the other). For each g we scan all
    Ewald-sphere solutions (rotation of the k0/k1 pair about g) and accept if any one fits.
    Simplification: no restriction to a single rotation axis (omega-only scans are stricter).
    Vectorised over all reflections.
    """
    g = reciprocal_vectors(cell, N) @ U.T  # lab frame
    shp = g.shape[:-1]
    g = g.reshape(-1, 3)
    gl = np.linalg.norm(g, axis=1)
    kmag = 1.0 / wavelength
    ca = np.cos(np.radians(half_angle_deg))
    sel = (gl > 0) & (gl < 2 * kmag)
    gs, gls = g[sel], gl[sel]
    gh = gs / gls[:, None]
    tmp = np.where(np.abs(gh[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    u1 = np.cross(gh, tmp); u1 /= np.linalg.norm(u1, axis=1, keepdims=True)
    u2 = np.cross(gh, u1)
    t = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
    # only z-components are needed
    uz = np.outer(u1[:, 2], np.cos(t)) + np.outer(u2[:, 2], np.sin(t))  # (M, S)
    s = np.sqrt(kmag**2 - (gls / 2) ** 2)[:, None]
    c0 = (-gs[:, 2:3] / 2 + s * uz) / kmag
    c1 = (gs[:, 2:3] / 2 + s * uz) / kmag
    ok = np.zeros(len(g), bool)
    ok[np.nonzero(sel)[0]] = np.any((c0 >= ca) & (c1 >= ca), axis=1)
    ok = ok.reshape(shp)
    ok[N, N, N] = True  # F(000) treated as known (= number of electrons)
    return ok


def symmetry_fill(F_obs, mask, s, N):
    """Baseline: fill unmeasured reflections from Friedel mates and space-group equivalents.

    Returns (F_filled, filled_mask). Uses F(hR) = F(h) exp(-2 pi i h.t) for each symop (R, t).
    """
    F = F_obs.copy()
    known = mask.copy()
    ops = list(s.spacegroup.operations()) if s.spacegroup else [gemmi.Op("x,y,z")]
    rng = range(-N, N + 1)
    for h in rng:
        for k in rng:
            for l in rng:
                i = (h + N, k + N, l + N)
                if not mask[i]:
                    continue
                for op in ops:
                    rot = np.array(op.rot) // gemmi.Op.DEN
                    tr = np.array(op.tran) / gemmi.Op.DEN
                    hr = np.array([h, k, l]) @ rot
                    ph = np.exp(-2j * np.pi * np.dot([h, k, l], tr))
                    for sign in (1, -1):
                        hh = sign * hr
                        if np.any(np.abs(hh) > N):
                            continue
                        j = tuple(hh + N)
                        if not known[j]:
                            v = F_obs[i] * ph
                            F[j] = v if sign == 1 else np.conj(v)
                            known[j] = True
    return F, known


def density(F, N, grid=48):
    """Electron density on a grid x grid x grid fractional mesh from the F cube (inverse FFT)."""
    G = np.zeros((grid,) * 3, np.complex128)
    r = np.arange(-N, N + 1)
    idx = np.ix_(r % grid, r % grid, r % grid)
    G[idx] = F
    # rho(x) ~ sum_h F(h) exp(-2 pi i h.x); numpy fftn uses exp(-) so it gives rho directly (up to 1/V)
    rho = np.fft.fftn(G).real
    return rho


def map_cc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def symmetry_known_fast(mask, hall, N):
    """Vectorised: which reflections are known after expanding `mask` with Friedel + space-group ops.
    (The filled values are exact copies with phase shifts, so for training only the mask matters.)"""
    sg = gemmi.find_spacegroup_by_ops(gemmi.symops_from_hall(hall))
    ops = list(sg.operations())
    hkl = hkl_cube(N).reshape(-1, 3)
    src = mask.reshape(-1)
    known = src.copy()
    hs = hkl[src]
    for op in ops:
        rot = np.array(op.rot) // gemmi.Op.DEN
        hr = hs @ rot
        for sign in (1, -1):
            hh = sign * hr
            ok = np.all(np.abs(hh) <= N, axis=1)
            j = (hh[ok] + N) @ np.array([(2 * N + 1) ** 2, 2 * N + 1, 1])
            known[j] = True
    return known.reshape(mask.shape)

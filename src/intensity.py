"""Intensity (|F|^2) completion baselines without AI.

Known set: DAC-measured reflections expanded by the Laue group (rotations +/- , no translations),
which is exactly xtal.symmetry_known_fast. Systematic absences are known from the space group.

Baselines
  laue     : missing I = 0
  wilson   : missing I = k * eps(h) * sum_j f_j(s)^2 * exp(-2 B s^2), k and B fitted to the measured data
  patterson: iterate  I -> P = FT(I) -> constraints on P -> I' = FT^-1(P') -> I'>=0, absences=0,
             measured I fixed.   constraints: 'pos' (P>=0) or 'trunc' (P < delta*max P(non-origin) -> 0)
"""
import numpy as np
import gemmi
import xtal


def stol2_grid(cell, N):
    """(sin theta / lambda)^2 = 1/(4 d^2) on the hkl cube."""
    g = xtal.reciprocal_vectors(cell, N)
    return (np.linalg.norm(g, axis=-1) ** 2) / 4.0


def absent_and_eps(hall, N):
    ops = gemmi.find_spacegroup_by_ops(gemmi.symops_from_hall(hall)).operations()
    hkl = xtal.hkl_cube(N).reshape(-1, 3)
    absent = np.array([ops.is_systematically_absent(list(map(int, h))) for h in hkl])
    eps = np.array([ops.epsilon_factor(list(map(int, h))) if any(h) else 1 for h in hkl], float)
    shp = (2 * N + 1,) * 3
    return absent.reshape(shp), eps.reshape(shp)


def sum_f2(structure, s2):
    """sum over unit-cell atoms of occ * f_j(s)^2 (no ADP), using IT92 form factors."""
    out = np.zeros_like(s2)
    counts = {}
    for site in structure.get_all_unit_cell_sites():
        el = site.element.name
        counts[el] = counts.get(el, 0.0) + site.occ
    for el, n in counts.items():
        e = gemmi.Element(el)
        ff = np.vectorize(e.it92.calculate_sf)(s2)
        out += n * ff ** 2
    return out


def wilson_fill(I, known, valid, absent, eps, sf2, s2, nshell=10):
    """Fit ln(<I_meas> / <eps*sum f^2>) = ln k - 2 B s^2 over resolution shells of the measured data."""
    m = known & valid & ~absent & (s2 > 0)
    exp0 = eps * sf2
    if m.sum() < 20:
        k, B = I[m].sum() / max(exp0[m].sum(), 1e-9), 0.0
    else:
        edges = np.quantile(s2[m], np.linspace(0, 1, nshell + 1))
        xs, ys = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = m & (s2 >= a) & (s2 <= b)
            if sel.sum() < 3: continue
            r = I[sel].mean() / exp0[sel].mean()
            if r > 0:
                xs.append(s2[sel].mean()); ys.append(np.log(r))
        if len(xs) >= 2:
            slope, icpt = np.polyfit(xs, ys, 1)
            k, B = np.exp(icpt), -slope / 2
        else:
            k, B = I[m].sum() / max(exp0[m].sum(), 1e-9), 0.0
    W = k * exp0 * np.exp(-2 * B * s2)
    out = np.where(known, I, W)
    out[absent | ~valid] = 0
    return out, (k, B)


def patterson(I, N, grid):
    G = np.zeros((grid,) * 3)
    r = np.arange(-N, N + 1) % grid
    G[np.ix_(r, r, r)] = I
    return np.fft.fftn(G).real


def from_patterson(P, N):
    A = np.fft.ifftn(P).real
    r = np.arange(-N, N + 1) % P.shape[0]
    return A[np.ix_(r, r, r)]


def patterson_iterate(I0, known, valid, absent, N, grid=48, iters=30, mode='pos', delta=0.05,
                      origin_radius=1):
    I = I0.copy(); Ik = I0[known & valid]
    for _ in range(iters):
        P = patterson(I, N, grid)
        if mode == 'pos':
            P = np.maximum(P, 0)
        elif mode == 'trunc':
            o = np.ones(P.shape, bool)
            rr = np.arange(-origin_radius, origin_radius + 1) % grid
            o[np.ix_(rr, rr, rr)] = False  # exclude origin peak when setting the threshold
            thr = delta * P[o].max()
            Pn = np.where(P > thr, P, 0)
            Pn[~o] = np.maximum(P[~o], 0)
            P = Pn
        In = from_patterson(P, N)
        In = np.maximum(In, 0)
        In[absent | ~valid] = 0
        In[known & valid] = Ik
        I = In
    return I


def mem_patterson(I0, known, use, F000sq, N, grid=48, iters=600, sig_rel=0.01, sig_abs=0.005, tol=1.0, info=None):
    """Maximum-entropy Patterson (cf. Palatinus, Steurer & Chapuis 2007, J. Appl. Cryst. 40, 456).

    Maximise S = -sum P ln(P/tau) (flat prior tau) subject to chi^2 = sum_known (I_cal - I_obs)^2 / s^2 -> N_known,
    with sum P fixed by I(000) = |F(000)|^2.  Exponentiated-gradient (Sakata-Sato-type multiplicative) updates
    P <- P exp(-eta dchi2/dP), renormalised, with an adaptive step (grow on success, halve on failure).
    Starting from the flat prior and stopping at chi^2 = N keeps the solution at maximum entropy.
    Returns completed intensities on the hkl cube (measured kept, unmeasured from the MEM Patterson, unused = 0).
    """
    r = np.arange(-N, N + 1) % grid
    ix = np.ix_(r, r, r)
    m = known & use
    Io = I0[m]
    s = sig_rel * Io + sig_abs * max(Io.mean(), 1e-12)
    w = np.zeros_like(I0); w[m] = 1.0 / s ** 2
    G3 = grid ** 3; nk = m.sum()
    S = G3 * F000sq
    P = np.full((grid,) * 3, S / G3)

    def chi_grad(P):
        Ical = np.fft.ifftn(P).real[ix]
        res = np.where(m, Ical - I0, 0.0)
        g = np.zeros((grid,) * 3); g[ix] = 2 * res * w
        return (res ** 2 * w).sum() / nk, np.fft.fftn(g).real / G3

    chi2, grad = chi_grad(P); eta = 0.5 / max(np.abs(grad).max(), 1e-30)
    it_ = 0
    for it_ in range(iters):
        if chi2 <= tol: break
        Pn = P * np.exp(np.clip(-eta * grad, -20, 20)); Pn *= S / Pn.sum()
        c2, g2 = chi_grad(Pn)
        if c2 < chi2:
            P, chi2, grad = Pn, c2, g2; eta *= 1.3
        else:
            eta *= 0.5
    if info is not None: info.update(iters=it_ + 1, chi2=float(chi2))
    Ical = np.fft.ifftn(P).real[ix]
    return np.where(m, I0, np.maximum(Ical, 0)) * use

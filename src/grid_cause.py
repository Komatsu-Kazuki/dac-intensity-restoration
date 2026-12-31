"""Treatment of the missing reflections in charge flipping (Table 4): grid_cf.py with additional variants.
fix0, wilson, shuffle: missing amplitudes fixed at zero, at their mean, at the true values permuted within resolution shells;
memsoft, AIsoft: missing amplitudes halfway between the estimate and the calculated value in every cycle.
usage: python grid_cause.py LIST.csv MODEL.pt OUT.json [--angle 35] [--wl 0.7107] [--workers 4] [--variants full,zero,mem,sparse,AI]
Each row of LIST.csv: cod_id, path, seed.  Resumable (finished structures in OUT.json are skipped)."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, csv, json, time, argparse, functools, collections
import numpy as np, scipy.fft as sf, gemmi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(1)
import xtal, train, grid_data as gd, grid_train as gt, grid_sparse as gs
from eval_atoms import peaks, score

MODEL = None; DAC = gd.dac_measured


class One(gt.Data):
    def __init__(self, r):
        for k in gd.PER_REFL: setattr(self, k, r[k])
        self.off = np.array([0, len(r['idx'])]); self.q = None
        for k in ('id', 'sg', 'hall', 'N', 'cell', 'kB'): setattr(self, k, np.array([r[k]]))


def gridpos(N, G, li):
    n = 2 * N + 1; h = np.stack([li // (n * n) - N, li // n % n - N, li % n - N]); return h


def put(v, h, G):
    """half-space values (and Friedel mates) on the rfft half grid"""
    A = np.zeros((G, G, G // 2 + 1), np.complex64 if np.iscomplexobj(v) else np.float32)
    for s, w in ((1, v), (-1, np.conj(v))):
        q = s * h; m = (q[2] >= 0); A[q[0][m] % G, q[1][m] % G, q[2][m]] = w[m]
    return A


def flip(E, obs, free, h, G, rng, iters=600, trials=2, kd=.3, soft=None, w=.5):
    T = torch.from_numpy; Sg = None if soft is None else T(put(soft.astype(np.float32), h, G)) > 0; Ag = T(put(E * obs, h, G)); Og = T(put(obs.astype(np.float32), h, G) > 0); Fr = T(put(free.astype(np.float32), h, G) > 0).float(); Fr[0, 0, 0] = 1; best, br = None, np.inf; g3 = (G,) * 3
    for _ in range(trials):
        F = T(put((E * obs * np.exp(1j * rng.uniform(-np.pi, np.pi, len(E)) * np.r_[0, np.ones(len(E) - 1)])).astype(np.complex64), h, G))
        for _ in range(iters):
            rho = torch.fft.irfftn(F, s=g3); d = kd * rho.std(); Fn = torch.fft.rfftn(torch.where(rho < d, -rho, rho)); a = Fn.abs(); q = Ag / a.clamp(min=1e-20); q = q if Sg is None else torch.where(Sg, w * q + 1 - w, q); F = Fn * torch.where(Og, q, Fr)
        r = float((a[Og] - Ag[Og]).abs().sum() / Ag[Og].sum())
        if r < br: best, br = torch.fft.irfftn(F, s=g3).numpy(), r
    return best, br


def best_cc(rho, ref):
    a = rho - rho.mean(); b = ref - ref.mean(); den = np.sqrt((a * a).sum() * (b * b).sum()); fb = np.conj(sf.rfftn(b)); best = (-1, None)
    for x in (a, np.roll(a[::-1, ::-1, ::-1], 1, axis=(0, 1, 2))):
        c = sf.irfftn(sf.rfftn(x) * fb, s=x.shape) / den; m = float(c.max())
        if m > best[0]: t = np.unravel_index(np.argmax(c), c.shape); best = (m, np.roll(x, tuple(-int(v) for v in t), axis=(0, 1, 2)))
    return best


def mem(I, fit, F000sq, h, G, iters=1500, sr=.003, sa=.0015):
    """intensity.mem_patterson with real FFTs on the half space"""
    m = fit; Io = I[m]; s = sr * Io + sa * Io.mean(); w = np.zeros(len(I)); w[m] = 1 / s ** 2; G3 = G ** 3; S = G3 * F000sq; P = np.full((G,) * 3, S / G3)
    q = np.where(h[2] >= 0, h, -h); q = (q[0] % G, q[1] % G, q[2]); nk = 2 * m.sum() - 1
    def cg(P):
        r = np.where(m, sf.rfftn(P)[q].real / G3 - I, 0); g = put((2 * r * w).astype(np.float64), h, G).astype(np.float64); c = r * r * w; return (2 * c.sum() - c[0]) / nk, sf.irfftn(g, s=(G,) * 3)
    c, g = cg(P); eta = .5 / max(np.abs(g).max(), 1e-30)
    for _ in range(iters):
        if c <= 1: break
        Pn = P * np.exp(np.clip(-eta * g, -20, 20)); Pn *= S / Pn.sum(); c2, g2 = cg(Pn)
        if c2 < c: P, c, g = Pn, c2, g2; eta *= 1.3
        else: eta *= .5
    return np.maximum(sf.rfftn(P)[q].real / G3, 0)


def expand_obs(path, rec):
    """Laue-averaged Fo^2 of a COD .hkl file on the scale of the calculated |F|^2; cf_measured.expand on the half space"""
    from validate_hkl import read_hkl
    hkl, fo2, _ = read_hkl(path); hkl = hkl.astype(int); fo2 = fo2.astype(float); ok = np.isfinite(fo2); hkl, fo2 = hkl[ok], fo2[ok]; N = rec['N']; n = 2 * N + 1; c = n ** 3 // 2
    S = np.zeros(n ** 3); C = np.zeros(n ** 3)
    for op in gemmi.symops_from_hall(rec['hall']).derive_symmorphic():
        h2 = hkl @ (np.array(op.rot) // op.DEN)
        for s in (1, -1):
            q = s * h2; m = (np.abs(q) <= N).all(1); p = (q[m] + N) @ np.array([n * n, n, 1]); np.add.at(S, p, fo2[m]); np.add.at(C, p, 1)
    p = rec['idx'].astype(np.int64) + c; meas = C[p] > 0; Io = np.where(meas, S[p] / np.maximum(C[p], 1), 0); Ic = rec['I'].astype(float); m = meas.copy(); m[0] = False
    w = np.where(m, 2, 0); k = (w * Io * Ic).sum() / (w * Ic ** 2).sum(); rf2 = np.abs(Io - k * Ic)[m].sum() / np.abs(Io)[m].sum(); meas[0] = True; Io = np.clip(Io / k, 0, None); Io[0] = Ic[0]
    return Io, meas, float(rf2)


def job(a):
    torch.set_num_threads(1); sid, path, seed, angle, wl, model, variants, hkl, fo, rep = a; global MODEL
    try:
        t0 = time.time(); gd.dac_measured = functools.partial(DAC, alpha=angle, wl=wl); rec = gd.make(path, sid, seed, 1); meas = np.ones(len(rec['I']), bool); extra = {}
        if hkl:         # same measured reflection set for Fcalc (fo = 0) and Fo^2 (fo = 1)
            Io, meas, rf2 = expand_obs(hkl, rec); extra = dict(R_F2=rf2, coverage=float((2 * meas.sum() - 1) / (2 * len(meas) - 1))); rec['known'] = (rec['known'].astype(bool) & meas).astype(np.uint8)
            if fo: rec['I'] = np.where(rec['absent'], 0, Io).astype(np.float32)
            H = gd.half_hkl(rec['N'])[rec['idx']]; s2 = gd.stol2(rec['cell'], H); q = (rec['known'] > 0) & ~rec['absent'] & (rec['W0'] > 0) & (s2 > 0)
            rec['kB'] = np.array([gd.ti.fit_kB(*(np.r_[v, v] for v in (rec['I'], rec['W0'], s2, q)))], np.float32)
        D = One(rec); N = rec['N']; G = 4 * N
        x, _, _, _, cond, sg, A = D.item(0, 0, gs.run_batch(D, [0], 0)[0]); I, W, known, use = A['I'], np.maximum(A['W'], 1e-12), A['known'], A['use']; tm = use & meas; miss = tm & ~known
        if miss.sum() < 5 or I[miss].sum() <= 0: return dict(id=sid, skip=True)
        if MODEL is None: MODEL = gt.VarUnrolled(None, K=3, w=32, base_w=96, pw=16); MODEL.load(model); MODEL.eval()
        import laue; _, p = laue.laue_table([rec['hall']], N); setattr(MODEL, f'lperm{N}', torch.from_numpy(p.astype(np.int32)))
        with torch.no_grad(): e = MODEL(torch.from_numpy(x)[None], torch.from_numpy(cond)[None], torch.tensor([sg]), lid=torch.tensor([0]))[0].numpy().reshape(-1)
        li = rec['idx'].astype(np.int64) + (2 * N + 1) ** 3 // 2; h = gridpos(N, G, li); E2 = np.clip(np.where(use, I / W, 0), 0, 50)
        st = xtal.load_structure(path); calc = gemmi.StructureFactorCalculatorX(st.cell); ph = np.angle([calc.calculate_sf_from_small_structure(st, v) for v in h.T.tolist()])
        F = {'full': E2, 'zero': E2 * known, 'sparse': np.where(known, E2, x[4].reshape(-1)[li]) * use, 'AI': np.where(known, E2, e[li]) * use}
        if 'mem' in variants or 'memsoft' in variants: F['mem'] = np.where(known, E2, np.clip(mem(I, known & use, I[0], h, {8: 48, 12: 64, 16: 80}[N]) / W, 0, 50)) * use
        rs = np.random.default_rng(seed); sh = np.where(known, E2, 1.) * use; s2 = gd.stol2(rec['cell'], h.T); ed = np.quantile(s2[miss], np.linspace(0, 1, 9)[1:-1]); bn = np.digitize(s2, ed); F['shuffle'] = sh.copy(); F['wilson'] = sh
        for b in range(8):
            j = np.nonzero(miss & (bn == b))[0]; F['shuffle'][j] = E2[rs.permutation(j)]
        F['fix0'] = E2 * known; F['AIsoft'] = F['AI']
        if 'mem' in F: F['memsoft'] = F['mem']
        ref = sf.irfftn(put((np.sqrt(E2 * tm) * np.exp(1j * ph)).astype(np.complex64), h, G), s=(G,) * 3)
        sites = st.get_all_unit_cell_sites(); heavy = np.array([s.fract.tolist() for s in sites if s.element.name not in ('H', 'D')]); allp = np.array([s.fract.tolist() for s in sites])
        atoms = lambda m: score(st.cell, (-heavy) % 1, (-allp) % 1, peaks(m, len(heavy)), .5)[0]
        r = dict(id=sid, sg=sg, system=train.crystal_system(sg), N=N, vol=st.cell.volume, miss=float((2 * (use & ~known).sum()) / (2 * use.sum() - 1)), ref_atoms=atoms(ref)); r.update(extra); rng = np.random.default_rng(seed + 10 ** 8 * rep)
        for v in variants:
            E = np.sqrt(F[v]); obs = {'zero': known & use, 'full': tm}.get(v, use); m, rc = flip(E, obs, use & ~obs, h, G, rng, soft=miss if v.endswith('soft') else None); cc, mm = best_cc(m, ref)
            mp = sf.irfftn(put((E * obs * np.exp(1j * ph)).astype(np.complex64), h, G), s=(G,) * 3); r.update({v: cc, v + ':atoms': atoms(mm), v + ':Rcf': rc, v + ':map2': float(np.corrcoef(mp.ravel(), ref.ravel())[0, 1])})
            if v not in ('full', 'zero'): r['mean:' + v] = float(F[v][miss].mean() / E2[miss].mean()); r['sd:' + v] = float(F[v][miss].std() / E2[miss].std()); r['cc:' + v] = float(np.corrcoef(F[v][miss], E2[miss])[0, 1]) if F[v][miss].std() > 1e-9 else 0.; r['R:' + v] = float(abs(F[v] * W - I)[miss].sum() / I[miss].sum())
        r['t'] = time.time() - t0; return r
    except Exception as ex: return dict(id=sid, err=repr(ex)[:200])


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(); ap.add_argument('list'); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--angle', type=float, default=35); ap.add_argument('--wl', type=float, default=.7107)
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--variants', default='full,zero,mem,sparse,AI'); ap.add_argument('--measured', default='', choices=['', 'fc', 'fo'], help='use the .hkl files of the list (column hkl): fc = calculated, fo = measured intensities'); ap.add_argument('--rep', type=int, default=0, help='repeat number: other random starting phases'); a = ap.parse_args(); V = a.variants.split(',')
    done = json.load(open(a.out)) if os.path.exists(a.out) else []; ids = {r['id'] for r in done}; J = [(r['cod_id'], r['path'], int(r['seed']), a.angle, a.wl, a.model, V, r.get('hkl') if a.measured else None, a.measured == 'fo', a.rep) for r in csv.DictReader(open(a.list)) if r['cod_id'] not in ids]; t = time.time()
    with Pool(a.workers) as p:
        for r in p.imap_unordered(job, J, 1):
            done.append(r); json.dump(done, open(a.out + '.tmp', 'w')); os.replace(a.out + '.tmp', a.out)
            if len(done) % 10 == 0 or 'err' in r: print(len(done), len(J), f'{time.time() - t:.0f}s', r.get('err', ''), flush=True)


if __name__ == '__main__':
    main()

"""Worked-example figure of the paper on the variable index cubes (Fig. 4; phasing as in grid_cf.py).
usage: python grid_example.py LIST.csv MODEL.pt OUT.png ID [ID ...]"""
import sys, os, csv, json
import numpy as np, torch, gemmi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtal, train, laue, patt_peaks as pp, grid_data as gd, grid_train as gt, grid_sparse as gs, grid_cf as gc
from scipy.optimize import nnls
from eval_atoms import peaks, score
import grid_base as gb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
torch.set_num_threads(1)
rows = {r['cod_id']: r for r in csv.DictReader(open(sys.argv[1]))}; ids = sys.argv[4:]
names = ['no fill', 'peak model', 'MEM', 'sparse', 'network', 'full']; NR = 4; UP = 128; cmap = plt.get_cmap('twilight'); pnorm = Normalize(-180, 180)
fig, axs = plt.subplots(NR * len(ids), 6, figsize=(16.8, 9.7 * len(ids))); summary = []


def cube(v, h, N):
    A = np.zeros((2 * N + 1,) * 3, v.dtype); A[tuple(h + N)] = v; A[tuple(-h + N)] = np.conj(v); return A


def fmap(c, h, G):   # Fourier synthesis on a G^3 grid from half-space coefficients
    import scipy.fft as sf
    return sf.irfftn(gc.put(c.astype(np.complex64), h, G), s=(G,) * 3)


for n, sid in enumerate(ids):
    rec = gd.make(rows[sid]['path'], sid, int(rows[sid]['seed']), 1); D = gc.One(rec); N = rec['N']; G = 4 * N
    x, _, _, _, cond, sg, A = D.item(0, 0, gs.run_batch(D, [0], 0)[0]); I, W, known, use, s2 = A['I'], np.maximum(A['W'], 1e-12), A['known'], A['use'], A['s2']; miss = use & ~known; kn = known & use
    M = gt.VarUnrolled(None, K=3, w=32, base_w=96, pw=16); M.load(sys.argv[2]); M.eval(); _, p = laue.laue_table([rec['hall']], N); setattr(M, f'lperm{N}', torch.from_numpy(p.astype(np.int32)))
    with torch.no_grad(): e = M(torch.from_numpy(x)[None], torch.from_numpy(cond)[None], torch.tensor([sg]), lid=torch.tensor([0]))[0].numpy().reshape(-1)
    li = rec['idx'].astype(np.int64) + (2 * N + 1) ** 3 // 2; h = gc.gridpos(N, G, li); E2 = np.clip(np.where(use, I / W, 0), 0, 50)
    st = xtal.load_structure(rows[sid]['path']); calc = gemmi.StructureFactorCalculatorX(st.cell); ph = np.angle([calc.calculate_sf_from_small_structure(st, v) for v in h.T.tolist()])
    # peak model: same steps as grid_base.job
    Wa = A['W']; Ic = gb.iterate(np.where(known, I, Wa) * use, known, use, h, G, 15); S = Wa / np.maximum(D.eps, 1); m2 = np.r_[.5, np.ones(len(I) - 1)] ** .5; mp = max(10, int(.03 * (2 * kn.sum() - 1)))
    for c in range(3):
        u, v = pp.find_peaks(np.maximum(fmap(Ic, h, G), 0), mp); C = S[:, None] * np.cos(2 * np.pi * h.T @ u.T); q, _ = nnls(C[kn] * m2[kn, None], (I * m2)[kn], maxiter=20 * C.shape[1]); Im = np.maximum(C @ q, 0)
        if miss.sum() > .5 * use.sum():
            sh = np.digitize(s2, np.quantile(s2[miss], np.linspace(0, 1, 9)[1:-1]))
            for b in range(8):
                m = miss & (sh == b)
                if m.sum() and Im[m].sum() > 0: Im[m] *= Wa[m].sum() / Im[m].sum()
        Ic = np.where(kn, I, Im) * use
    F = {'full': E2, 'no fill': E2 * known, 'MEM': np.where(known, E2, np.clip(gc.mem(I, kn, I[0], h, {8: 48, 12: 64, 16: 80}[N]) / W, 0, 50)) * use, 'sparse': np.where(known, E2, x[4].reshape(-1)[li]) * use,
         'network': np.where(known, E2, e[li]) * use, 'peak model': np.where(known, E2, np.clip(Ic / W, 0, 50)) * use}
    ref = fmap(np.sqrt(E2) * np.exp(1j * ph), h, G); sites = st.get_all_unit_cell_sites(); heavy = (-np.array([t.fract.tolist() for t in sites if t.element.name not in ('H', 'D')])) % 1; allp = (-np.array([t.fract.tolist() for t in sites])) % 1
    rng = np.random.default_rng(int(rows[sid]['seed'])); cf = {}
    for v in ('full', 'no fill', 'MEM', 'sparse', 'network', 'peak model'):      # order of grid_cf.py, so the starting phases are those of the tables
        obs = kn if v == 'no fill' else use; m, _ = gc.flip(np.sqrt(F[v]), obs, use & ~obs, h, G, rng); cf[v] = gc.best_cc(m, ref)[1]
    c3 = lambda v: cube(v, h, N); U, MI = c3(use) > 0, c3(miss) > 0; w0 = np.r_[0, np.ones(len(I) - 1)]
    fr = [MI.take(N, axis=k).sum() / max(U.take(N, axis=k).sum(), 1) for k in range(3)]; ax0 = int(np.argmax(fr)); lab = 'hkl'; rest = [lab[j] for j in range(3) if j != ax0]; sec = lambda B: B.take(N, axis=ax0)
    gx, gy = np.meshgrid(np.arange(-N, N + 1), np.arange(-N, N + 1), indexing='ij'); smax = np.percentile(sec(c3(E2))[sec(U)], 98)
    patt = lambda v, obs: (lambda z: z / z.std())(fmap(np.where(obs, F[v] - 1, 0) * w0, h, UP)); Pf = patt('full', use); Q = Pf.copy(); r0 = round(3 / 32 * UP); r = np.arange(-r0, r0 + 1) % UP; Q[np.ix_(r, r, r)] = -1e9; kP = np.unravel_index(np.argmax(Q), Q.shape)[ax0]
    k0 = np.unravel_index(np.argmax(ref), ref.shape)[ax0] * UP / G; k0 = int(round(k0)) % UP; T = np.linspace(0, 1, UP, endpoint=False); a_, b_, c_ = [k for k in range(3)]
    row = dict(id=sid, N=N, miss=float((2 * miss.sum()) / (2 * use.sum() - 1)), plane=lab[ax0], cell=[round(t, 3) for t in st.cell.parameters])
    for c, v in enumerate(names):
        obs = kn if v == 'no fill' else use; amp = np.sqrt(F[v]) * obs; import scipy.fft as sf
        q = np.where(h[2] >= 0, 1, -1); qh = tuple((h * q) % G); fc = sf.rfftn(cf[v])[qh]; phi = ph if v == 'full' else np.angle(np.where(q > 0, fc, np.conj(fc))); w = E2 * w0
        dphi = np.degrees(np.abs(np.angle(np.exp(1j * (phi - ph))))); perr = float((w * dphi).sum() / w.sum()); R = float(np.abs(F[v] * W - I)[miss].sum() / I[miss].sum())
        X = axs[NR * n, c]; e2 = sec(c3(amp ** 2)); pp_ = np.degrees(np.angle(sec(c3(np.exp(1j * phi))))); u, mi = sec(U), sec(MI); shown = u & (e2 > 0); shown[N, N] = False; sz = 140 * (8.5 / (N + .5)) ** 2 * np.clip(e2 / smax, 0, 1.5)
        X.scatter(gx[shown], gy[shown], s=sz[shown], c=pp_[shown], cmap=cmap, norm=pnorm, edgecolors=np.where(mi[shown][:, None], [[0, 0, 0, 1]], [[0, 0, 0, 0]]), linewidths=.6)
        if v == 'no fill': X.scatter(gx[u & mi], gy[u & mi], marker='x', s=5, c='0.6', linewidths=.5)
        lim = [np.abs(g[u]).max() + 1 for g in (gx, gy)]; L = max(lim); X.set_xlim(-L, L); X.set_ylim(-L, L); X.set_aspect('equal'); X.set_xlabel(rest[0], style='italic'); X.set_ylabel(rest[1], style='italic'); X.tick_params(labelsize=7)
        X.set_title(v + (f'  $R$ = {R:.2f}' if v not in ('no fill', 'full') else '') + (f'\nphase error {perr:.0f}°' if v != 'full' else '\ntrue phases'), fontsize=10)
        Pv = patt(v, obs); cp = float(np.corrcoef(Pv.ravel(), Pf.ravel())[0, 1]); X = axs[NR * n + 1, c]; sl = Pv.take(kP, axis=ax0).T; X.imshow(sl, origin='lower', cmap='magma', extent=[0, 1, 0, 1], interpolation='nearest', vmin=-2, vmax=8); X.contour(T, T, sl, levels=[2, 4, 6], colors='w', linewidths=.35); X.set_title(f'{v}  Patterson CC={cp:.2f}', fontsize=10)
        mp_ = fmap(amp * np.exp(1j * ph), h, G); cc2 = float(np.corrcoef(mp_.ravel(), ref.ravel())[0, 1]); z = fmap(amp * np.exp(1j * ph), h, UP); z /= z.std(); sl = z.take(k0, axis=ax0).T; X = axs[NR * n + 2, c]; X.imshow(sl, origin='lower', cmap='viridis', extent=[0, 1, 0, 1], interpolation='nearest', vmin=-1.5, vmax=6); X.contour(T, T, sl, levels=[1.5, 3, 4.5, 6], colors='w', linewidths=.4); X.set_title(f'{v}  map CC={cc2:.2f}', fontsize=10)
        at = float(score(st.cell, heavy, allp, peaks(cf[v], len(heavy)), .5)[0]); mh = fmap(np.where(q > 0, fc, np.conj(fc)), h, UP); X = axs[NR * n + 3, c]; X.imshow(np.clip(mh.max(axis=ax0), 0, None).T, origin='lower', cmap='gray_r', extent=[0, 1, 0, 1], interpolation='nearest'); hp = np.delete(heavy, ax0, axis=1); X.scatter(hp[:, 0], hp[:, 1], s=14, facecolors='none', edgecolors='r', linewidths=.7); X.set_title(f'{v}  CF: {at:.0%} of atoms found', fontsize=10)
        for j in (1, 2, 3): axs[NR * n + j, c].set_xticks([]); axs[NR * n + j, c].set_yticks([])
        row[v] = dict(R=R, perr=perr, pcc=cp, cc=cc2, atoms=at)
    axs[NR * n, 0].text(-.42, .5, f'COD {sid} ({train.crystal_system(int(D.sg[0]))})\n35°, Mo Kα, missing {row["miss"]:.0%}\nsection ${lab[ax0]}$ = 0', transform=axs[NR * n, 0].transAxes, rotation=90, va='center', ha='center', fontsize=10); summary.append(row); print(json.dumps(row), flush=True)
plt.tight_layout(rect=(0, 0, .93, 1)); cax = fig.add_axes([.945, .86, .010, .10]); cb = fig.colorbar(plt.cm.ScalarMappable(norm=pnorm, cmap=cmap), cax=cax); cb.set_label('phase (°)', fontsize=9); cb.set_ticks([-180, -90, 0, 90, 180]); cb.ax.tick_params(labelsize=8)
plt.savefig(sys.argv[3], dpi=170); json.dump(summary, open(sys.argv[3].replace('.png', '.json'), 'w'), indent=1)

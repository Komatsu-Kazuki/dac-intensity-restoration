"""Worked-example figure, crystallographer style.
Row 1 (per structure): central reciprocal-lattice section; each reflection is a circle whose area is proportional
  to |E|^2 (normalised intensity) and whose colour is its phase.  Measured / filled phases are those of the
  charge-flipping solution (moved onto the true origin and hand); the 'full' panel shows the true phases.
  Reflections lost in the DAC are drawn as grey crosses in 'no fill' and with a black edge where they are filled.
Row 2: Fourier map section with the true phases (shows the elongation along the missing direction).
Row 3: charge-flipping map (projection) with the true atom positions (red circles).
usage: python example_fig2.py ID [ID ...] --out fig.png [--model ... --masks ...]"""
import sys, os, argparse, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, train_unroll as tu, intensity as it, xtal, laue, prep_peaks
from cf_eval import to_grid, from_grid, best_cc, charge_flip
from eval_atoms import peaks, score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

ap = argparse.ArgumentParser(); ap.add_argument('ids', nargs='+'); ap.add_argument('--out', required=True)
ap.add_argument('--d', default='../data/ds_N8'); ap.add_argument('--cif', default='../data/cod/cif')
ap.add_argument('--model', default='runs/w96_K3_dual_mo2_model.pt'); ap.add_argument('--masks', default='masks_test_a35_wl0.7107.npy')
ap.add_argument('--json', default=''); ap.add_argument('--sparsefeat', action='store_true'); ap.add_argument('--cols', default='no fill,peak model,MEM,AI,full'); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--label', default='35°, MoKα'); ap.add_argument('--up', type=int, default=4, help='Fourier interpolation factor for the maps (zero padding; no smoothing)')
a = ap.parse_args()
torch.set_num_threads(4)
D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2; G = 32
Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
masks = np.load(os.path.join(a.d, a.masks))
lid_np, perms = laue.laue_table(D['hall'], N)
model = tu.Unrolled(N=N, K=3, w=32, base_w=96, pw=16); model.set_laue(perms)
model.load_state_dict(torch.load(a.model, map_location='cpu')); model.eval()
idx = {str(s): j for j, s in enumerate(D['id'])}
ds = ti.DSI(D, Wz, masks, None, N, False)
prep_peaks.G.update(D=D, N=N, hkl=xtal.hkl_cube(N).astype(float), ds=ds)
names = a.cols.split(',')
NR = 4   # rows per structure
cmap = plt.get_cmap('twilight'); pnorm = Normalize(-180, 180)
fig, axs = plt.subplots(NR * len(a.ids), len(names), figsize=(2.8 * len(names), 10.6 * len(a.ids)))
summary = []
for n_id, sid in enumerate(a.ids):
    i = idx[sid]; rng = np.random.default_rng(a.seed)
    x, y, known, use, cond, sg, I, Wexp = ds.item(i, 0)
    pk = (np.expm1(prep_peaks.feature(i, 0).astype(np.float32) / 40.0) * use).astype(np.float32)
    import sparse_patt
    _, eps_f = it.absent_and_eps(str(D['hall'][i]), N); eps_f = np.maximum(eps_f, 1); S_f = Wexp / eps_f
    spf = sparse_patt.sparse_fill(np.where(use & (S_f > 0), I / np.maximum(S_f, 1e-12), 0.0), known, use, N, 64, 0.01)
    if a.sparsefeat:
        E2c = np.nan_to_num(np.clip(np.where(known, I / np.maximum(Wexp, 1e-12), spf / eps_f) * use, 0, 50))
        x[4] = (np.expm1(np.round(40 * np.log1p(E2c)) / 40.0) * use).astype(np.float32)
    else:
        x[4] = pk
    with torch.no_grad():
        eK = model(torch.from_numpy(x)[None], torch.from_numpy(cond)[None], torch.tensor([sg]), return_all=True,
                   lid=torch.tensor([int(lid_np[i])]))[-1][0].numpy()
    kn = known & use; miss = use & ~known
    I_ai = np.where(known, I, eK * Wexp); I_ai[~use] = 0
    I_mem = it.mem_patterson(I, known, use, abs(D['F'][i][N, N, N]) ** 2, N, iters=1500, sig_rel=0.003, sig_abs=0.0015)
    W = np.where(use, np.maximum(Wexp, 1e-12), 1.0)
    ph = np.angle(D['F'][i])
    E = lambda Iv, obs: np.sqrt(np.clip(Iv / W, 0, 50)) * obs
    ref = np.fft.ifftn(to_grid(E(I, use) * np.exp(1j * ph), N, G)).real
    st = xtal.load_structure(os.path.join(a.cif, sid + '.cif'))
    sites = st.get_all_unit_cell_sites()
    heavy = (-np.array([t.fract.tolist() for t in sites if t.element.name not in ('H', 'D')])) % 1
    allp = (-np.array([t.fract.tolist() for t in sites])) % 1
    I_pk = np.where(known, I, pk * Wexp); I_pk[~use] = 0
    I_sp = np.where(known, I, spf * S_f); I_sp[~use] = 0
    var = {'sparse': (I_sp, use), 'no fill': (I, kn), 'peak model': (I_pk, use), 'MEM': (I_mem, use), 'AI': (I_ai, use), 'full': (I, use)}
    GU = G * a.up
    def patt(Iv, obs):   # origin-removed sharpened Patterson: coefficients E^2 - 1 (|h| <= N), Fourier-interpolated
        c_ = np.where(obs, np.clip(Iv / W, 0, 50) - 1, 0.0); c_[N, N, N] = 0
        return np.fft.ifftn(to_grid(c_, N, GU)).real
    Pfull = patt(I, use); Pfull /= Pfull.std()
    fr = [miss.take(N, axis=ax).sum() / max(use.take(N, axis=ax).sum(), 1) for ax in range(3)]
    ax0 = int(np.argmax(fr)); lab = ['h', 'k', 'l']; rest = [lab[j] for j in range(3) if j != ax0]
    gx, gy = np.meshgrid(np.arange(-N, N + 1), np.arange(-N, N + 1), indexing='ij')
    sec = lambda A: A.take(N, axis=ax0)
    row = dict(id=sid, system=train.crystal_system(int(D['sg'][i])), miss=float(miss.sum() / use.sum()), plane=f'{lab[ax0]}=0')
    smax = None
    for c, nm in enumerate(names):
        Iv, obs = var[nm]
        amp = E(Iv, obs)
        rho, _ = charge_flip(amp, obs, N, G, 600, 2, rng, 0.3, free=use & ~obs)
        cc, m = best_cc(rho, ref, return_map=True)
        frac = score(st.cell, heavy, allp, peaks(m, len(heavy)), 0.5)[0]
        phi = ph if nm == 'full' else np.angle(from_grid(np.fft.fftn(m), N, G))
        w = (E(I, use) ** 2) * use; w[N, N, N] = 0
        dphi = np.degrees(np.abs(np.angle(np.exp(1j * (phi - ph)))))
        perr = float((w * dphi).sum() / w.sum())
        # --- row 1: reciprocal lattice section
        A = axs[NR * n_id, c]
        e2 = sec(amp ** 2); pp = np.degrees(sec(phi)); u = sec(use); mi = sec(miss); kk = sec(kn)
        if smax is None: smax = np.percentile(sec(E(I, use) ** 2)[u], 98)
        size = 140 * np.clip(e2 / smax, 0, 1.5)
        shown = u & (e2 > 0); shown[N, N] = False   # F(000) not drawn
        A.scatter(gx[shown], gy[shown], s=size[shown], c=pp[shown], cmap=cmap, norm=pnorm,
                  edgecolors=np.where(mi[shown][:, None], [[0, 0, 0, 1]], [[0, 0, 0, 0]]), linewidths=0.6)
        if nm == 'no fill':
            A.scatter(gx[u & mi], gy[u & mi], marker='x', s=6, c='0.6', linewidths=0.5)
        A.set_xlim(-N - 1, N + 1); A.set_ylim(-N - 1, N + 1); A.set_aspect('equal')
        A.set_xlabel(rest[0]); A.set_ylabel(rest[1]); A.tick_params(labelsize=7)
        t = nm + (f'  R={np.abs(Iv[miss]-I[miss]).sum()/I[miss].sum():.2f}' if nm in ('peak model', 'MEM', 'sparse', 'AI') else '')
        A.set_title(t + (f'\nphase error {perr:.0f}°' if nm != 'full' else '\ntrue phases'), fontsize=8.5)
        # --- Patterson row: section through the strongest non-origin peak of the full Patterson, perpendicular to axis ax0
        Pv = patt(Iv, obs); Pv /= Pv.std()
        if c == 0:
            Q = Pfull.copy(); r0 = 3 * a.up
            for dx in range(-r0, r0 + 1):
                for dy in range(-r0, r0 + 1):
                    for dz in range(-r0, r0 + 1): Q[dx % GU, dy % GU, dz % GU] = -1e9
            kP = np.unravel_index(np.argmax(Q), Q.shape)[ax0]
        slp = Pv.take(kP, axis=ax0).T
        ccp = float(np.corrcoef(Pv.ravel(), Pfull.ravel())[0, 1])
        A = axs[NR * n_id + 1, c]
        A.imshow(slp, origin='lower', cmap='magma', extent=[0, 1, 0, 1], interpolation='nearest', vmin=-2, vmax=8)
        A.contour(np.linspace(0, 1, GU, endpoint=False), np.linspace(0, 1, GU, endpoint=False), slp, levels=[2, 4, 6], colors='w', linewidths=0.35)
        A.set_title(f'{nm}  Patterson CC={ccp:.2f}', fontsize=8.5); A.set_xticks([]); A.set_yticks([])
        row.setdefault('patt_cc', {})[nm] = ccp
        # --- row 2: true-phase Fourier map section
        mp = np.fft.ifftn(to_grid(amp * np.exp(1j * ph), N, G)).real
        cc2 = xtal.map_cc(mp, ref); k0 = np.unravel_index(np.argmax(ref), ref.shape)[ax0]
        mph = np.fft.ifftn(to_grid(amp * np.exp(1j * ph), N, GU)).real; mph /= mph.std()
        sl = mph.take(k0 * a.up, axis=ax0).T
        A = axs[NR * n_id + 2, c]
        A.imshow(sl, origin='lower', cmap='viridis', extent=[0, 1, 0, 1], interpolation='nearest', vmin=-1.5, vmax=6)
        A.contour(np.linspace(0, 1, GU, endpoint=False), np.linspace(0, 1, GU, endpoint=False), sl, levels=[1.5, 3, 4.5, 6], colors='w', linewidths=0.4)
        A.set_title(f'{nm}  map CC={cc2:.2f}', fontsize=8.5); A.set_xticks([]); A.set_yticks([])
        # --- row 3: charge-flipping map
        mh = np.fft.ifftn(to_grid(from_grid(np.fft.fftn(m), N, G), N, G * a.up)).real   # same map, Fourier-interpolated
        A = axs[NR * n_id + 3, c]; A.imshow(np.clip(mh.max(axis=ax0), 0, None).T, origin='lower', cmap='gray_r', extent=[0, 1, 0, 1], interpolation='nearest')
        hp = np.delete(heavy, ax0, axis=1)
        A.scatter(hp[:, 0], hp[:, 1], s=14, facecolors='none', edgecolors='r', linewidths=0.7)
        A.set_title(f'{nm}  CF: {frac:.0%} of atoms found', fontsize=8.5); A.set_xticks([]); A.set_yticks([])
        row[nm] = dict(map_cc=float(cc2), cf_atoms=float(frac), phase_err=perr)
    axs[NR * n_id, 0].text(-0.42, 0.5, f'COD {sid} ({row["system"]})\n{a.label}, missing {row["miss"]:.0%}\nsection {row["plane"]}',
                          transform=axs[NR * n_id, 0].transAxes, rotation=90, va='center', ha='center', fontsize=9)
    summary.append(row); print(json.dumps(row), flush=True)
plt.tight_layout(rect=(0, 0, 0.93, 1))
cax = fig.add_axes([0.945, 0.86, 0.010, 0.10])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=pnorm, cmap=cmap), cax=cax); cb.set_label('phase (°)', fontsize=8); cb.set_ticks([-180, -90, 0, 90, 180]); cb.ax.tick_params(labelsize=7)
plt.savefig(a.out, dpi=200)
if a.json: json.dump(summary, open(a.json, 'w'), indent=1)

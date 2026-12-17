"""MEM Patterson vs sparse Patterson, with and without normalization.

Same structures and DAC masks as the CF runs (runs/cf/mo2_angle_35_*, test masks, MoKa 35 deg).
  mem:raw    MEM on raw intensities I (as in the paper; sum fixed by |F(000)|^2)
  mem:E      MEM on eps*E^2 (normalized; sum fixed by |F(000)|^2 / (k Sigma f^2(0)))
  sp:raw     sparse (non-negative L1 point model) on raw I (one global scale)
  sp:E       sparse on eps*E^2 (as in the paper)
Metrics: missing-region R(I), sharpened-Patterson CC with the full data (E^2-1 coefficients), and (2) the map CC
with true phases (amplitudes E) against the full-data map.
usage: python mem_norm.py OUT.json --systems ... --per-system 30 [--masks masks_test_a35_wl0.7107.npy]
"""
import sys, os, json, argparse, collections, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, intensity as it, xtal, sparse_patt as sp
from cf_eval import to_grid

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--d', default='../data/ds_N8')
ap.add_argument('--masks', default='masks_test_a35_wl0.7107.npy'); ap.add_argument('--systems', default='')
ap.add_argument('--per-system', type=int, default=30); ap.add_argument('--c_raw', type=float, default=0.003)
a = ap.parse_args()
D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2; G = 32
Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
masks = np.load(os.path.join(a.d, a.masks))
keep = train.quality_filter(D, N) & Wz['ok']
te = np.random.default_rng(0).permutation(np.nonzero(keep)[0]); te = te[:len(te) // 20]
ds = ti.DSI(D, Wz, masks, te, N, False, kB=None)
cnt = collections.Counter(); rows = []; t0 = time.time()
for i in te:
    sysn = train.crystal_system(int(D['sg'][i]))
    if cnt[sysn] >= a.per_system or (a.systems and sysn not in a.systems.split(',')): continue
    x, y, known, use, cond, sg, I, Wexp = ds.item(i, 0)
    miss = use & ~known
    if miss.sum() == 0 or I[miss].sum() <= 0: continue
    cnt[sysn] += 1
    _, eps = it.absent_and_eps(str(D['hall'][i]), N); eps = np.maximum(eps, 1)
    S = Wexp / eps                                   # point-atom scale: I / S = eps * E^2
    F000sq = abs(D['F'][i][N, N, N]) ** 2
    kn = known & use
    E2 = lambda Iv: np.where(use & (Wexp > 0), Iv / np.maximum(Wexp, 1e-12), 0.0)
    R = lambda Iv: float(np.abs(Iv[miss] - I[miss]).sum() / I[miss].sum())
    Pfull = sp.sharp_patt(E2(I), use, N)
    PC = lambda Iv: sp.cc(sp.sharp_patt(E2(Iv), use, N), Pfull)
    ph = np.angle(D['F'][i])
    ref = np.fft.ifftn(to_grid(np.sqrt(np.clip(E2(I), 0, 50)) * use * np.exp(1j * ph), N, G)).real
    M2 = lambda Iv: xtal.map_cc(np.fft.ifftn(to_grid(np.sqrt(np.clip(E2(Iv), 0, 50)) * use * np.exp(1j * ph), N, G)).real, ref)
    out = {}
    out['zero'] = np.where(kn, I, 0.0)
    out['mem:raw'] = it.mem_patterson(I, known, use, F000sq, N, iters=1500, sig_rel=0.003, sig_abs=0.0015)
    y = np.where(use & (S > 0), I / np.maximum(S, 1e-12), 0.0)          # eps*E^2
    y000 = F000sq / max(float(Wexp[N, N, N]), 1e-12)                     # E^2(000) = |F000|^2 / (k Sigma f^2(0))
    out['mem:E'] = it.mem_patterson(y, known, use, y000, N, iters=1500, sig_rel=0.003, sig_abs=0.0015) * S
    out['sp:E'] = np.where(known, I, sp.sparse_fill(y, known, use, N, 64, 0.01) * S) * use
    sc = float(I[kn].mean())
    out['sp:raw'] = np.where(known, I, sp.sparse_fill(np.where(use, I / sc, 0.0), known, use, N, 64, a.c_raw) * sc) * use
    r = dict(id=str(D['id'][i]), system=sysn, miss=float(miss.sum() / use.sum()))
    for k, Iv in out.items():
        if k != 'zero': r['R:' + k] = R(Iv)
        r['P:' + k] = PC(Iv); r['M:' + k] = M2(Iv)
    rows.append(r)
    print(f"{len(rows):3d} {sysn:12s} miss {r['miss']:.2f} " + ' '.join(f"{k} {v:.3f}" for k, v in r.items() if k.startswith('R:')) + f" ({time.time()-t0:.0f}s)", flush=True)
    json.dump(rows, open(a.out, 'w'), indent=1)

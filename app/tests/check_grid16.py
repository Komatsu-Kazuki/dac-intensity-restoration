"""Check the application with the final model (index cubes N = 8, 12, 16) against the evaluation code of the paper
(src/grid_data.py, grid_sparse.py, grid_train.py) on simulated DAC data of COD structures.
Both paths get the same measured reflections.  Small differences can remain for
structures of high symmetry: reflections with the same sin(theta)/lambda lie on the shell boundaries of the Wilson fit, and
rounding in the last digits decides their shell and changes k and B slightly.  R(I) is the error of the restored reflections against the true |F|^2.
usage: python check_grid16.py LIST.csv MODEL.pt OUTDIR [--n 9]      (LIST.csv: cod_id, path, seed; see src/make_list.py)
"""
import sys, os, csv, argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(HERE), HERE]
from dac_restore import core, fileio                                          # noqa: E402  (also puts ../src on sys.path)
from check_against_training import composition, write_info_cif               # noqa: E402
import xtal, laue, grid_data as gd, grid_train as gt, grid_sparse as gs, grid_cf as gc   # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument('list'); ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--n', type=int, default=9)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(4); want = {n: -(-a.n // 3) for n in gd.NS}; worst = 0.0
M = gt.VarUnrolled(None, K=3, w=32, base_w=96, pw=16); M.load(a.model); M.eval()
for r in csv.DictReader(open(a.list)):
    if not any(want.values()): break
    if not os.path.exists(r['path']): continue
    s = xtal.load_structure(r['path']); c = s.cell; N = gd.choose_N((c.a, c.b, c.c))
    if not want[N]: continue
    try: rec = gd.make(r['path'], r['cod_id'], int(r['seed']), 1)
    except ValueError: continue
    H = gd.half_hkl(N)[rec['idx']]; kn = rec['known'].astype(bool); D = gc.One(rec)
    x, _, _, _, cond, sg, A = D.item(0, 0, gs.run_batch(D, [0], 0)[0]); miss = A['use'] & ~kn
    if miss.sum() < 20: continue
    want[N] -= 1; I = rec['I'].astype(float); sc = 5e4 / I[1:].max()
    _, p = laue.laue_table([rec['hall']], N); setattr(M, f'lperm{N}', torch.from_numpy(p.astype(np.int32)))
    with torch.no_grad(): e = M(torch.from_numpy(x)[None], torch.from_numpy(cond)[None], torch.tensor([sg]), lid=torch.tensor([0]))[0].numpy().reshape(-1)
    ref = e[rec['idx'].astype(np.int64) + (2 * N + 1) ** 3 // 2] * A['W']
    b = os.path.join(a.out, r['cod_id']); m = kn & (np.arange(len(I)) > 0)
    fileio.write_hklf4(b + '.hkl', [(*map(int, h), v * sc, .02 * v * sc + .5, 0) for h, v in zip(H[m], I[m])]); write_info_cif(b + '.cif', s, composition(s, False))
    info, data = fileio.read_crystal_info(b + '.cif'), fileio.read_hklf4(b + '.hkl'); q = dict(log=lambda *t: None)
    k = core.restore(data, info, a.model, core.Options(dmin_out=.8), **q).stats['wilson_k'] / sc      # training data are on the absolute scale
    res = core.restore(data, info, a.model, core.Options(dmin_out=.8, f000=float(np.sqrt(I[0] / k))), **q); y = (res.arrays['eK'] * res.arrays['Wexp'])[tuple((H + N).T)] / sc
    R = lambda v: np.abs(v - I)[miss].sum() / I[miss].sum(); d = np.abs(y - ref)[miss].sum() / ref[miss].sum(); worst = max(worst, d)
    print(f"{r['cod_id']} N={N} No. {sg} missing {miss.sum() / A['use'].sum():.2f}  R(I) paper {R(ref):.4f} application {R(y):.4f}  difference {d:.5f}", flush=True)
print('largest difference between the two paths', f'{worst:.5f}'); sys.exit(int(worst > .05))

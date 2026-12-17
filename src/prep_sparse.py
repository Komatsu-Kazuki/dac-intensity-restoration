"""Precompute the sparse-Patterson completion for every structure and DAC mask (AI input feature, replaces the
peak-model channel).  Batched FISTA in PyTorch (GPU recommended; CPU works but is slow).

Model (see sparse_patt.py): eps*E^2(h) = sum_u w_u exp(2 pi i h.u/G), w >= 0, L1 on w (origin free),
fitted to the measured reflections only (h != 0).  lam = c * max|A^T y|, c = 0.01, G = 64, 400 iterations.
Output in the same format as prep_peaks.py (quantised E^2 = I/Wexp of the completed set, uint8 40*log1p),
so it can be passed to run_gpu.py --peaks unchanged.
-> SHARD_DIR/sparse_K4[_wl<wl>].npz (key 'q').  Resumable: finished parts of --part structures are kept in --partdir.
usage: python prep_sparse.py SHARD_DIR [--wl 0.7107] [--K 4] [--bs 32] [--G 64] [--iters 400] [--c 0.01] [--limit 0]
"""
import sys, os, time, argparse
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, intensity as it, xtal


class Items(torch.utils.data.Dataset):
    def __init__(self, D, ds, N, pairs):
        self.D, self.ds, self.N, self.pairs = D, ds, N, pairs
        self.eps_cache = {}

    def __len__(self): return len(self.pairs)

    def __getitem__(self, j):
        i, k = self.pairs[j]
        x, E2, known, use, cond, sg, I, Wexp = self.ds.item(i, k)
        hall = str(self.D['hall'][i])
        if hall not in self.eps_cache:
            self.eps_cache[hall] = it.absent_and_eps(hall, self.N)[1]
        eps = np.maximum(self.eps_cache[hall], 1)
        S = Wexp / eps
        y = np.where(use & (S > 0), I / np.maximum(S, 1e-12), 0.0)            # eps * E^2
        fit = known & use; fit[self.N, self.N, self.N] = False
        return (torch.from_numpy(y.astype(np.float32)), torch.from_numpy(fit), torch.from_numpy(use),
                torch.from_numpy(known), torch.from_numpy((I / np.maximum(Wexp, 1e-12) * use).astype(np.float32)),
                torch.from_numpy(eps.astype(np.float32)), i, k)


def sparse_batch(y, fit, N, G, c, iters, dev):
    B = y.shape[0]; n = 2 * N + 1
    r = torch.arange(-N, N + 1, device=dev) % G
    lin = (r[:, None, None] * G * G + r[None, :, None] * G + r[None, None, :]).reshape(-1)
    fitf = fit.reshape(B, -1).float(); yf = y.reshape(B, -1) * fitf

    def A(w):          # (B,G,G,G) -> (B, n^3) on the cube, masked
        return torch.fft.ifftn(w, dim=(1, 2, 3)).real.reshape(B, -1)[:, lin] * (G ** 3) * fitf

    def AT(v):
        C = torch.zeros(B, G ** 3, device=dev); C[:, lin] = v * fitf
        return torch.fft.fftn(C.reshape(B, G, G, G), dim=(1, 2, 3)).real

    g0 = AT(yf); lam = c * g0.reshape(B, -1)[:, 1:].abs().amax(1).view(B, 1, 1, 1)
    pen = torch.ones(1, G, G, G, device=dev); pen[0, 0, 0, 0] = 0
    L = float(G ** 3)
    w = torch.zeros(B, G, G, G, device=dev); z = w.clone(); t = 1.0
    for _ in range(iters):
        g = AT(A(z) - yf)
        wn = torch.clamp(z - (g + lam * pen) / L, min=0)
        tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    out = torch.fft.ifftn(w, dim=(1, 2, 3)).real.reshape(B, -1)[:, lin] * (G ** 3)
    return torch.clamp(out, min=0).reshape(B, n, n, n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('d'); ap.add_argument('--wl', type=float, default=0.7107)
    ap.add_argument('--K', type=int, default=4); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--G', type=int, default=64); ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--c', type=float, default=0.01); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--out', default='')
    ap.add_argument('--part', type=int, default=1000); ap.add_argument('--partdir', default='')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
    wf = train.wl_files(a.d, len(D['id']), a.wl)
    masks = np.load(wf['masks']); kB = np.load(wf['kB'])
    keep = train.quality_filter(D, N) & Wz['ok']; idx = np.nonzero(keep)[0]
    if a.limit: idx = np.random.default_rng(0).permutation(idx)[:len(idx) // 20][:a.limit]   # test structures first
    ds = ti.DSI(D, Wz, masks, idx, N, False, kB=kB)
    out_path = a.out or wf['peaks'].replace('peaks_K4', 'sparse_K4')
    n3 = (2 * N + 1) ** 3; n = len(D['id'])
    # resumable: the structures are processed in parts of --part structures; each finished part is saved to --partdir
    # (e.g. on Google Drive) and skipped on a rerun.  The parts are merged into out_path at the end.
    partdir = a.partdir or (out_path[:-4] + '_parts'); os.makedirs(partdir, exist_ok=True)
    parts = [idx[j:j + a.part] for j in range(0, len(idx), a.part)]
    t0 = time.time()
    for pi, pidx in enumerate(parts):
        pf = os.path.join(partdir, f'part{pi:03d}_of{len(parts):03d}.npz')
        if os.path.exists(pf): continue
        pairs = [(int(i), k) for i in pidx for k in range(a.K)]
        dl = torch.utils.data.DataLoader(Items(D, ds, N, pairs), batch_size=a.bs, num_workers=a.workers)
        q = np.zeros((len(pidx), a.K, n3), np.uint8); pos = {int(i): j for j, i in enumerate(pidx)}
        for y, fit, use, known, E2k, eps, ii, kk in dl:
            y, fit = y.to(dev), fit.to(dev)
            with torch.no_grad():
                pe = sparse_batch(y, fit, N, a.G, a.c, a.iters, dev).cpu().numpy()          # eps*E^2 model
            use, known, E2k, eps = use.numpy(), known.numpy(), E2k.numpy(), eps.numpy()
            E2 = np.where(known, E2k, pe / eps) * use                                         # back to E^2 = I/Wexp
            E2 = np.nan_to_num(np.clip(E2, 0, 50))
            qq = np.round(40 * np.log1p(E2)).astype(np.uint8).reshape(len(ii), -1)
            for b in range(len(ii)): q[pos[int(ii[b])], int(kk[b])] = qq[b]
        np.savez(pf + '.tmp.npz', q=q, idx=pidx); os.replace(pf + '.tmp.npz', pf)
        print(f'part {pi+1}/{len(parts)} saved ({time.time()-t0:.0f}s)', flush=True)
    q = np.zeros((n, a.K, n3), np.uint8)
    for pi in range(len(parts)):
        z = np.load(os.path.join(partdir, f'part{pi:03d}_of{len(parts):03d}.npz')); q[z['idx']] = z['q']
    np.savez_compressed(out_path, q=q, ids=np.asarray(D['id']).astype(str))
    print('done', out_path, f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

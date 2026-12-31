"""Sparse-Patterson pre-completion (5th network input) for the variable-cube data set; GPU recommended.
Same model as prep_sparse.py (non-negative L1, c = 0.01, G = 64, 400 FISTA iterations), with real FFTs.
-> OUT_DIR/sparse_XXXX.npy, uint8 (K, reflections), 40*log1p(E^2).  Finished shards are skipped on a rerun.
usage: python grid_sparse.py OUT_DIR [--bs 64] [--time-only 5]
"""
import sys, os, glob, argparse, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_train import Data
from grid_data import NS, stol2
import xtal


def fista(pos, wt, y, G, c, iters):
    """pos (B, M): index in the (G, G, G) grid of each measured half-space reflection, wt: 1 where measured (0 = padding).
    w is real and centrosymmetric, so the full-space operators reduce to cosine sums over the half-space."""
    B = y.shape[0]; dev = y.device; nz = G // 2 + 1
    neg = lambda p: torch.stack([(-(p // (G * G))) % G, (-(p // G % G)) % G, (-(p % G)) % G])
    h, k, l = pos // (G * G), pos // G % G, pos % G; mh, mk, ml = neg(pos)
    up = l < nz; r = torch.where(up, h * G * nz + k * nz + l, mh * G * nz + mk * nz + ml)      # position in the rfft half-grid
    lf = torch.where(up, l, ml); both = (lf == 0) | (2 * lf == G)                               # planes stored with both mates
    rm = torch.where(both, torch.where(up, mh * G * nz + mk * nz + ml, h * G * nz + k * nz + l), r)
    def A(w): return torch.fft.rfftn(w, dim=(1, 2, 3)).real.reshape(B, -1).gather(1, r) * wt
    def AT(v):
        C = torch.zeros(B, G * G * nz, device=dev); C.scatter_add_(1, r, v * wt)
        C.scatter_add_(1, rm, torch.where(both, v * wt, torch.zeros_like(v)))
        return torch.fft.irfftn(torch.complex(C, torch.zeros_like(C)).view(B, G, G, nz), s=(G,) * 3, dim=(1, 2, 3)) * G ** 3
    g0 = AT(y); lam = c * g0.reshape(B, -1)[:, 1:].abs().amax(1).view(B, 1, 1, 1); pen = torch.ones(1, G, G, G, device=dev); pen[0, 0, 0, 0] = 0
    L = float(G ** 3); w = torch.zeros(B, G, G, G, device=dev); z = w.clone(); t = 1.0
    for _ in range(iters):
        wn = torch.clamp(z - (AT(A(z) - y * wt) + lam * pen) / L, min=0); tn = (1 + (1 + 4 * t * t) ** .5) / 2
        z = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    F = torch.fft.rfftn(w, dim=(1, 2, 3)).real.reshape(B, -1)
    return F, r


def one(D, i, k, G):
    a, b = D.off[i], D.off[i + 1]; N = int(D.N[i]); n = 2 * N + 1; li = D.idx[a:b].astype(np.int64) + n ** 3 // 2
    h = np.stack([li // (n * n) - N, li // n % n - N, li % n - N], 1); s2 = stol2(D.cell[i], h)
    kk, B = map(float, D.kB[i, k]); S = kk * D.W0[a:b].astype(float) * np.exp(-2 * B * s2) / np.maximum(D.eps[a:b], 1)
    use = ~D.absent[a:b] & (D.W0[a:b] > 0); known = (D.known[a:b] >> k & 1).astype(bool)
    y = np.where(use & (S > 0), D.I[a:b] / np.maximum(S, 1e-12), 0); fit = known & use; fit[0] = False
    p = (h[:, 0] % G) * G * G + (h[:, 1] % G) * G + h[:, 2] % G
    return p, y.astype(np.float32), fit, use, known, np.maximum(D.eps[a:b], 1).astype(np.float32)


def run_batch(D, idx, k, G=64, c=.01, iters=400, dev='cpu'):
    Z = [one(D, i, k, G) for i in idx]; M = max(len(z[0]) for z in Z)
    pad = lambda v, t: torch.from_numpy(np.stack([np.r_[z, np.zeros(M - len(z), z.dtype)] for z in v]).astype(t)).to(dev)
    p, y, fit = pad([z[0] for z in Z], np.int64), pad([z[1] for z in Z], np.float32), pad([z[2] for z in Z], np.float32)
    with torch.no_grad(): F, r = fista(p, fit, y * fit, G, c, iters); m = F.gather(1, r).clamp(min=0).cpu().numpy()
    out = []
    for z, f in zip(Z, m):
        _, yy, _, use, known, eps = z
        e2 = np.nan_to_num(np.clip(np.where(known, yy, f[:len(yy)]) / eps * use, 0, 50)); out.append(np.round(40 * np.log1p(e2)).astype(np.uint8))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('d'); ap.add_argument('--bs', type=int, default=64); ap.add_argument('--G', type=int, default=64)
    ap.add_argument('--time-only', type=int, default=0, help='time this many batches and stop'); a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; fs = sorted(glob.glob(os.path.join(a.d, 'shard_[0-9][0-9][0-9][0-9].npz'))); t = time.time()
    D = Data(a.d, sparse=False); n0 = r0 = 0; K = D.kB.shape[1]; todo = [f for f in fs if not os.path.exists(f.replace('shard_', 'sparse_')[:-4] + '.npy')]; nb = 0
    for si, f in enumerate(fs):
        z = np.load(f); n, m = len(z['id']), len(z['idx']); out = f.replace('shard_', 'sparse_')[:-4] + '.npy'
        if not os.path.exists(out):
            q = np.zeros((K, m), np.uint8); order = np.argsort(np.diff(z['off']))
            for k in range(K):
                for j in range(0, n, a.bs):
                    ii = order[j:j + a.bs]
                    for i, v in zip(ii, run_batch(D, n0 + ii, k, a.G, dev=dev)): q[k, z['off'][i]:z['off'][i + 1]] = v
                    nb += 1
                    if a.time_only and nb == a.time_only:
                        if dev == 'cuda': torch.cuda.synchronize()
                        s = (time.time() - t) / nb; tot = len(D) * K / a.bs; print(f'{s:.2f} s per batch, about {tot * s / 3600:.1f} h in total'); return
            np.save(out + '.tmp.npy', q); os.replace(out + '.tmp.npy', out); print(f'shard {si + 1}/{len(fs)} {time.time() - t:.0f}s', flush=True)
        n0 += n; r0 += m


if __name__ == '__main__':
    main()

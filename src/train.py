"""Train a small 3D U-Net to complete missing complex structure factors under DAC masks.

Pipeline per sample:
  true F (hkl cube) -> DAC mask (random orientation) -> expand by Friedel + space-group symmetry
  (classical, exact) -> the network predicts F only where it is still unknown.
So any gain over the symmetry baseline is attributable to the learned model.

usage: python train.py SHARD_DIR OUT_DIR [--epochs 8] [--masks 4] [--alpha 35] [--wl 0.4959]
"""
import sys, os, glob, argparse, time, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn
import gemmi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtal

torch.set_num_threads(4)


# ---------------------------------------------------------------- data
def load_shards(d):
    keys = ['F', 'valid', 'cell', 'sg', 'hall', 'id']
    out = {k: [] for k in keys}
    for f in sorted(glob.glob(os.path.join(d, 'shard_*.npz'))):
        z = np.load(f)
        for k in keys: out[k].append(z[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def _masks_for(args):
    i, cell, hall, valid, N, K, wl, alpha, seed = args
    rng = np.random.default_rng(seed)
    c = gemmi.UnitCell(*map(float, cell))
    res = []
    for _ in range(K):
        m = xtal.dac_mask(c, N, xtal.random_rotation(rng), wl, alpha) & valid
        k = xtal.symmetry_known_fast(m, str(hall), N) & valid
        res.append(np.packbits(k.reshape(-1)))
    return i, np.stack(res)


def wl_files(d, n, wl=None):
    """file names of the training masks / Wilson kB / peak feature for a wavelength (default 0.4959 A keeps the old names).
    wl defaults to the environment variable GENF_WL."""
    wl = float(wl if wl is not None else os.environ.get('GENF_WL', 0.4959))
    t = '' if abs(wl - 0.4959) < 1e-6 else f'_wl{wl:g}'
    return dict(masks=os.path.join(d, f'masks_K4_a35_wl{wl:g}_n{n}.npy'), kB=os.path.join(d, f'kB_K4{t}.npy'),
                peaks=os.path.join(d, f'peaks_K4{t}.npz'), wl=wl)


def precompute_masks(D, N, K, wl, alpha, cache):
    if os.path.exists(cache):
        return np.load(cache)
    from multiprocessing import Pool
    n = len(D['id'])
    jobs = [(i, D['cell'][i], D['hall'][i], D['valid'][i], N, K, wl, alpha, 1000 + i) for i in range(n)]
    out = np.zeros((n, K, ((2 * N + 1) ** 3 + 7) // 8), np.uint8)
    t = time.time()
    with Pool(4) as p:
        for j, (i, r) in enumerate(p.imap_unordered(_masks_for, jobs, chunksize=64)):
            out[i] = r
            if (j + 1) % 5000 == 0: print(f'masks {j+1}/{n} {time.time()-t:.0f}s', flush=True)
    np.save(cache, out)
    return out


def inv_d_grid(cell, N):
    g = xtal.reciprocal_vectors(gemmi.UnitCell(*map(float, cell)), N)
    return np.linalg.norm(g, axis=-1).astype(np.float32)


class DS(torch.utils.data.Dataset):
    def __init__(self, D, masks, idx, N, train):
        self.D, self.masks, self.idx, self.N, self.train = D, masks, idx, N, train
        self.n3 = (2 * N + 1) ** 3

    def __len__(self): return len(self.idx)

    def __getitem__(self, j):
        i = self.idx[j]
        D, N = self.D, self.N
        F = D['F'][i]; valid = D['valid'][i]
        k = np.random.randint(self.masks.shape[1]) if self.train else 0
        known = np.unpackbits(self.masks[i, k])[:self.n3].astype(bool).reshape(valid.shape)
        v = known & valid; v[N, N, N] = False
        # normalise with the KNOWN reflections only (no information leak from the missing ones)
        scale = np.sqrt((np.abs(F[v]) ** 2).mean()) + 1e-8 if v.any() else 1.0
        Fn_ = F / scale
        x = np.stack([Fn_.real * known, Fn_.imag * known, known, valid, inv_d_grid(D['cell'][i], N)]).astype(np.float32)
        y = np.stack([Fn_.real, Fn_.imag]).astype(np.float32)
        cell = D['cell'][i].astype(np.float32).copy()
        cond = np.concatenate([cell[:3] / 10.0, np.cos(np.radians(cell[3:])), [np.log(scale) / 5.0]]).astype(np.float32)
        return x, y, known, valid, cond, int(D['sg'][i]), i


def quality_filter(D, N):
    """Drop entries that break normalisation: non-finite F (complex64 overflow), dummy cells,
    too few reflections, or a few reflections dominating the power."""
    F, v = D['F'], D['valid'].copy()
    v[:, N, N, N] = False
    fin = np.isfinite(F).all(axis=(1, 2, 3))
    A = np.where(fin[:, None, None, None], np.abs(F).astype(np.float64), 0)
    nv = v.sum((1, 2, 3))
    sc = np.sqrt((A ** 2 * v).sum((1, 2, 3)) / np.maximum(nv, 1))
    mx = (A * v).max((1, 2, 3)) / np.maximum(sc, 1e-12)
    return fin & (nv >= 200) & (sc > 1e-3) & (mx < 50) & (D['cell'][:, :3].min(1) >= 2.0)


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, ci, co, cdim):
        super().__init__()
        self.c1 = nn.Conv3d(ci, co, 3, padding=1); self.c2 = nn.Conv3d(co, co, 3, padding=1)
        self.n1 = nn.GroupNorm(8, co); self.n2 = nn.GroupNorm(8, co)
        self.film = nn.Linear(cdim, 2 * co)

    def forward(self, x, c):
        h = Fn.silu(self.n1(self.c1(x)))
        g, b = self.film(c).chunk(2, -1)
        h = h * (1 + g[..., None, None, None]) + b[..., None, None, None]
        return Fn.silu(self.n2(self.c2(h)))


class UNet3D(nn.Module):
    def __init__(self, cin=5, w=32, cdim=64):
        super().__init__()
        self.sg = nn.Embedding(231, 32)
        self.cm = nn.Sequential(nn.Linear(7 + 32, cdim), nn.SiLU(), nn.Linear(cdim, cdim))
        self.e1 = Block(cin, w, cdim); self.e2 = Block(w, 2 * w, cdim); self.e3 = Block(2 * w, 4 * w, cdim)
        self.d2 = Block(6 * w, 2 * w, cdim); self.d1 = Block(3 * w, w, cdim)
        self.out = nn.Conv3d(w, 2, 1)

    def forward(self, x, cond, sg):
        c = self.cm(torch.cat([cond, self.sg(sg)], -1))
        S = x.shape[-1]
        x = Fn.pad(x, (0, 3, 0, 3, 0, 3))  # 17 -> 20
        h1 = self.e1(x, c)
        h2 = self.e2(Fn.avg_pool3d(h1, 2), c)
        h3 = self.e3(Fn.avg_pool3d(h2, 2), c)
        u2 = self.d2(torch.cat([Fn.interpolate(h3, size=h2.shape[-3:]), h2], 1), c)
        u1 = self.d1(torch.cat([Fn.interpolate(u2, size=h1.shape[-3:]), h1], 1), c)
        o = self.out(u1)[..., :S, :S, :S]
        # enforce Friedel's law F(-h) = conj F(h)
        of = torch.flip(o, dims=(-3, -2, -1))
        return torch.stack([(o[:, 0] + of[:, 0]) / 2, (o[:, 1] - of[:, 1]) / 2], 1)


def combine(pred, x, known):
    k = known[:, None].float()
    return x[:, :2] * k + pred * (1 - k)


# ---------------------------------------------------------------- metrics
def crystal_system(sg):
    return ('triclinic' if sg <= 2 else 'monoclinic' if sg <= 15 else 'orthorhombic' if sg <= 74 else
            'tetragonal' if sg <= 142 else 'trigonal' if sg <= 167 else 'hexagonal' if sg <= 194 else 'cubic')


def evaluate(model, loader, N, max_batches=None):
    model.eval(); rows = []
    with torch.no_grad():
        for b, (x, y, known, valid, cond, sg, _) in enumerate(loader):
            if max_batches and b >= max_batches: break
            p = combine(model(x, cond, sg), x, known)
            for j in range(len(x)):
                v = valid[j].numpy(); kn = known[j].numpy(); miss = v & ~kn
                Ft = (y[j, 0] + 1j * y[j, 1]).numpy() * v
                Fp = (p[j, 0] + 1j * p[j, 1]).numpy() * v
                Fb = Ft * kn
                rt = xtal.density(Ft, N)
                r = dict(sg=int(sg[j]), miss=float(miss.sum() / v.sum()),
                         cc_base=xtal.map_cc(rt, xtal.density(Fb, N)), cc_model=xtal.map_cc(rt, xtal.density(Fp, N)))
                # exclude systematic absences (|F| ~ 0) from the amplitude/phase metrics
                miss_m = miss & (np.abs(Ft) > 1e-3 * np.abs(Ft[v]).max())
                if miss_m.any():
                    miss = miss_m
                    at, ap = np.abs(Ft[miss]), np.abs(Fp[miss])
                    r['R_amp'] = float(np.abs(at - ap).sum() / at.sum())
                    dphi = np.angle(Fp[miss] * np.conj(Ft[miss]))
                    r['phase_err_deg'] = float(np.degrees((np.abs(dphi) * at).sum() / at.sum()))
                rows.append(r)
    model.train()
    return rows


def summarize(rows):
    import collections
    g = collections.defaultdict(list)
    for r in rows: g[crystal_system(r['sg'])].append(r)
    g['ALL'] = rows
    out = {}
    for k in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'ALL']:
        rs = g.get(k, [])
        if not rs: continue
        rm = [r for r in rs if 'R_amp' in r]
        out[k] = dict(n=len(rs), missing=np.mean([r['miss'] for r in rs]),
                      cc_base=np.mean([r['cc_base'] for r in rs]), cc_model=np.mean([r['cc_model'] for r in rs]),
                      R_amp=np.mean([r['R_amp'] for r in rm]) if rm else None,
                      phase_err=np.mean([r['phase_err_deg'] for r in rm]) if rm else None)
    return out


def fmt(s):
    lines = [f"{'system':13s} {'n':>5s} {'missing':>8s} {'CC sym':>7s} {'CC AI':>7s} {'R_amp':>6s} {'phase°':>7s}"]
    for k, v in s.items():
        lines.append(f"{k:13s} {v['n']:5d} {v['missing']:8.3f} {v['cc_base']:7.3f} {v['cc_model']:7.3f} "
                     f"{(v['R_amp'] or 0):6.3f} {(v['phase_err'] or 0):7.1f}")
    return '\n'.join(lines)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('d'); ap.add_argument('out')
    ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--masks', type=int, default=4)
    ap.add_argument('--alpha', type=float, default=35); ap.add_argument('--wl', type=float, default=0.4959)
    ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--width', type=int, default=32); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = load_shards(a.d)
    if a.limit:
        D = {k: v[:a.limit] for k, v in D.items()}
    N = (D['F'].shape[1] - 1) // 2
    masks = precompute_masks(D, N, a.masks, a.wl, a.alpha,
                             os.path.join(a.d, f'masks_K{a.masks}_a{a.alpha}_wl{a.wl}_n{len(D["id"])}.npy'))
    keep = quality_filter(D, N)
    print(f'quality filter: keep {keep.sum()} / {len(keep)}', flush=True)
    rng = np.random.default_rng(0); perm = rng.permutation(np.nonzero(keep)[0]); n = len(perm)
    nte = max(1, n // 20)
    te, va, tr = perm[:nte], perm[nte:2 * nte], perm[2 * nte:]
    json.dump({'test_ids': D['id'][te].tolist()}, open(os.path.join(a.out, 'split.json'), 'w'))
    mk = lambda idx, train: torch.utils.data.DataLoader(DS(D, masks, idx, N, train), batch_size=a.bs,
                                                        shuffle=train, num_workers=0)
    ltr, lva, lte = mk(tr, True), mk(va, False), mk(te, False)
    model = UNet3D(w=a.width)
    print('params', sum(p.numel() for p in model.parameters()), 'train', len(tr), 'val', len(va), 'test', len(te), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(ltr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    t0 = time.time(); step = 0; hist = []
    for ep in range(a.epochs):
        tot = 0; nb = 0
        for x, y, known, valid, cond, sg, _ in ltr:
            p = model(x, cond, sg)
            miss = (valid & ~known)[:, None].float()
            loss = (((p - y) ** 2) * miss).sum() / miss.sum().clamp(min=1)
            opt.zero_grad()
            if not torch.isfinite(loss):
                print('non-finite loss, batch skipped', flush=True); sched.step(); continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item(); nb += 1; step += 1
            if step % 100 == 0:
                print(f'ep {ep} step {step}/{steps} loss {tot/nb:.4f} {time.time()-t0:.0f}s', flush=True)
        s = summarize(evaluate(model, lva, N, max_batches=20))
        hist.append({'epoch': ep, 'train_loss': tot / nb, 'val': s})
        print(f'== epoch {ep} train_loss {tot/nb:.4f}\n' + fmt(s), flush=True)
        torch.save(model.state_dict(), os.path.join(a.out, 'model.pt'))
        json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1, default=float)
    s = summarize(evaluate(model, lte, N))
    print('== TEST\n' + fmt(s), flush=True)
    json.dump({'test': s, 'args': vars(a)}, open(os.path.join(a.out, 'test_results.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()

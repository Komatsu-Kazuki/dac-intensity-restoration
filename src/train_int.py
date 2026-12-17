"""Train a 3D U-Net to complete missing INTENSITIES I = |F|^2 under DAC masks.

Per sample: known = DAC-measured + Laue-equivalent reflections; systematic absences known.
Intensities are Wilson-normalised, E^2 = I / (k * eps * sum f^2 * exp(-2 B s^2)), with k and B
fitted to the KNOWN reflections only. The network predicts E^2 at the missing reflections (L1 loss).
Evaluation compares with the classical Wilson + Patterson-positivity iteration, and also runs that
iteration starting from the AI prediction.

usage: python train_int.py SHARD_DIR OUT_DIR CIF_DIR [--epochs 2] [--eval-only]
"""
import sys, os, json, argparse, time, collections
import numpy as np, torch, torch.nn.functional as Fn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, intensity as it

torch.set_num_threads(4)


def fit_kB(I, W0, s2, m, nshell=10):
    if m.sum() < 20:
        return max(I[m].sum() / max(W0[m].sum(), 1e-9), 1e-9), 0.0
    edges = np.quantile(s2[m], np.linspace(0, 1, nshell + 1))
    xs, ys = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = m & (s2 >= a) & (s2 <= b)
        if sel.sum() < 3: continue
        r = I[sel].mean() / max(W0[sel].mean(), 1e-12)
        if r > 0: xs.append(s2[sel].mean()); ys.append(np.log(r))
    if len(xs) >= 2:
        slope, icpt = np.polyfit(xs, ys, 1)
        return float(np.exp(icpt)), float(np.clip(-slope / 2, -5, 20))
    return max(I[m].sum() / max(W0[m].sum(), 1e-9), 1e-9), 0.0


class DSI(torch.utils.data.Dataset):
    def __init__(self, D, Wz, masks, idx, N, train_, kB=None, peaks=None):
        self.D, self.Wz, self.masks, self.idx, self.N, self.train = D, Wz, masks, idx, N, train_
        self.kB = kB  # optional precomputed (n, n_masks, 2) Wilson k and B
        self.peaks = peaks  # optional (n, n_masks, (2N+1)^3) uint8: Patterson peak-model E^2, q=40*log1p(E^2)
        self.n3 = (2 * N + 1) ** 3

    def __len__(self): return len(self.idx)

    def item(self, i, k):
        D, N = self.D, self.N
        valid = D['valid'][i]; absent = self.Wz['absent'][i]
        I = (np.abs(D['F'][i].astype(np.complex128)) ** 2) * valid
        W0 = self.Wz['W'][i].astype(np.float64); s2 = self.Wz['s2'][i].astype(np.float64)
        known = np.unpackbits(self.masks[i, k])[:self.n3].astype(bool).reshape(valid.shape) & valid
        use = valid & ~absent & (W0 > 0)
        m = known & use & (s2 > 0)
        if self.kB is not None:
            kk, B = float(self.kB[i, k, 0]), float(self.kB[i, k, 1])
        else:
            kk, B = fit_kB(I, W0, s2, m)
        Wexp = kk * W0 * np.exp(-2 * B * s2)
        E2 = np.where(use & (Wexp > 0), I / np.maximum(Wexp, 1e-12), 0.0)
        E2 = np.clip(E2, 0, 50)
        if self.peaks is not None:   # 5th channel: Patterson peak-model completion (E^2)
            pk = np.expm1(self.peaks[i, k].astype(np.float32) / 40.0).reshape(valid.shape) * use
        else:
            pk = np.zeros_like(s2)
        x = np.stack([E2 * known, known, use, np.sqrt(s2) * 2, pk]).astype(np.float32)
        cell = D['cell'][i].astype(np.float32)
        cond = np.concatenate([cell[:3] / 10.0, np.cos(np.radians(cell[3:])), [B / 10.0]]).astype(np.float32)
        return x, E2.astype(np.float32), known, use, cond, int(D['sg'][i]), I, Wexp

    def __getitem__(self, j):
        i = self.idx[j]
        k = np.random.randint(self.masks.shape[1]) if self.train else 0
        x, y, known, use, cond, sg, _, _ = self.item(i, k)
        return x, y, known, use, cond, sg, i


def predict(model, x, cond, sg):
    o = model(x, cond, sg)[:, 0]  # Friedel-symmetric channel
    return Fn.softplus(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('d'); ap.add_argument('out'); ap.add_argument('cifdir')
    ap.add_argument('--epochs', type=int, default=2); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--limit-test', type=int, default=0)
    ap.add_argument('--iters', type=int, default=30); ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--limit-train', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
    masks = np.load(os.path.join(a.d, f'masks_K4_a35_wl0.4959_n{len(D["id"])}.npy'))
    keep = train.quality_filter(D, N) & Wz['ok']
    rng = np.random.default_rng(0); perm = rng.permutation(np.nonzero(keep)[0]); n = len(perm)
    nte = max(1, n // 20); te, va, tr = perm[:nte], perm[nte:2 * nte], perm[2 * nte:]
    if a.limit_train: tr = tr[:a.limit_train]
    if a.limit_test: te = te[:a.limit_test]
    json.dump({'test_ids': D['id'][te].tolist()}, open(os.path.join(a.out, 'split.json'), 'w'))
    model = train.UNet3D()
    if not a.eval_only:
        ltr = torch.utils.data.DataLoader(DSI(D, Wz, masks, tr, N, True), batch_size=a.bs, shuffle=True)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        steps = a.epochs * len(ltr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
        lva = torch.utils.data.DataLoader(DSI(D, Wz, masks, va[:400], N, False), batch_size=a.bs)
        hist = []
        t0 = time.time(); step = 0
        for ep in range(a.epochs):
            tot = nb = 0
            for x, y, known, use, cond, sg, _ in ltr:
                p = predict(model, x, cond, sg)
                miss = (use & ~known).float()
                loss = (torch.abs(p - y) * miss).sum() / miss.sum().clamp(min=1)
                opt.zero_grad()
                if not torch.isfinite(loss): sched.step(); continue
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
                tot += loss.item(); nb += 1; step += 1
                if step % 100 == 0: print(f'ep {ep} step {step}/{steps} L1(E2) {tot/nb:.4f} {time.time()-t0:.0f}s', flush=True)
            # validation L1(E2) on missing reflections (fixed mask 0)
            model.eval(); vt = vn = 0
            with torch.no_grad():
                for x, y, known, use, cond, sg, _ in lva:
                    p = predict(model, x, cond, sg); miss = (use & ~known).float()
                    vt += (torch.abs(p - y) * miss).sum().item(); vn += miss.sum().item()
            model.train()
            hist.append({'epoch': ep, 'train': tot / max(nb, 1), 'val': vt / max(vn, 1)})
            print(f'== epoch {ep} train L1 {tot/max(nb,1):.4f} val L1 {vt/max(vn,1):.4f}', flush=True)
            json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
            torch.save(model.state_dict(), os.path.join(a.out, 'model.pt'))
    else:
        model.load_state_dict(torch.load(os.path.join(a.out, 'model.pt')))
    # ---------------- evaluation
    model.eval(); ds = DSI(D, Wz, masks, te, N, False); rows = []; t0 = time.time()
    with torch.no_grad():
        for c, i in enumerate(te):
            x, y, known, use, cond, sg, I, Wexp = ds.item(i, 0)
            miss = use & ~known
            if miss.sum() == 0 or I[miss].sum() <= 0: continue
            p = predict(model, torch.from_numpy(x)[None], torch.from_numpy(cond)[None], torch.tensor([sg]))[0].numpy()
            absent = D['valid'][i] & ~use
            valid = D['valid'][i]
            I_w = np.where(known, I, Wexp); I_w[~use] = 0
            I_ai = np.where(known, I, p * Wexp); I_ai[~use] = 0
            I_pw = it.patterson_iterate(I_w, known, valid, absent | ~use, N, 48, a.iters, 'pos')
            I_pai = it.patterson_iterate(I_ai, known, valid, absent | ~use, N, 48, a.iters, 'pos')
            r = dict(id=str(D['id'][i]), sg=sg, miss=float(miss.sum() / use.sum()))
            for name, Ip in (('wilson', I_w), ('patt(W)', I_pw), ('AI', I_ai), ('AI+patt', I_pai)):
                r[name + ':R'] = float(np.abs(Ip[miss] - I[miss]).sum() / I[miss].sum())
                r[name + ':corr'] = float(np.corrcoef(Ip[miss], I[miss])[0, 1]) if Ip[miss].std() > 0 and I[miss].std() > 0 else 0.0
            rows.append(r)
            if (c + 1) % 200 == 0: print(f'eval {c+1}/{len(te)} {time.time()-t0:.0f}s', flush=True)
    names = ['wilson', 'patt(W)', 'AI', 'AI+patt']
    g = collections.defaultdict(list)
    for r in rows: g[train.crystal_system(r['sg'])].append(r)
    g['ALL'] = rows; summary = {}
    for metric, agg, label in (('R', np.median, 'R(I) on missing, median (lower=better; 0-fill = 1.0)'),
                               ('corr', np.mean, 'corr(I) on missing, mean (higher=better)')):
        print('\n' + label)
        print(f"{'system':13s} {'n':>4s} {'miss':>5s} " + ' '.join(f'{n:>9s}' for n in names))
        for k in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'ALL']:
            rs = g.get(k, [])
            if not rs: continue
            vals = [float(agg([r[f'{n}:{metric}'] for r in rs])) for n in names]
            summary.setdefault(k, {'n': len(rs)}).update({f'{n}:{metric}': v for n, v in zip(names, vals)})
            print(f"{k:13s} {len(rs):4d} {np.mean([r['miss'] for r in rs]):5.2f} " + ' '.join(f'{v:9.3f}' for v in vals))
    json.dump({'summary': summary, 'rows': rows, 'args': vars(a)}, open(os.path.join(a.out, 'test_results.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

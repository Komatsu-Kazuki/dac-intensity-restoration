"""Unrolled network for intensity completion: U-Net prediction followed by K differentiable cycles of
   [E^2 -> Patterson (FFT) -> positivity (ReLU) -> back to E^2 -> small CNN correction -> E^2 >= 0 -> known fixed]

Works in Wilson-normalised E^2 (a sharpened Patterson). Initialised from a trained train_int.py model.

usage: python train_unroll.py SHARD_DIR OUT_DIR CIF_DIR --init RUN_DIR/model.pt [--epochs 3] [--K 3]
"""
import sys, os, json, argparse, time, collections
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, intensity as it

torch.set_num_threads(4)


class Unrolled(nn.Module):
    def __init__(self, N=8, G=32, K=3, w=32, base_w=32, pw=0):
        super().__init__()
        self.N, self.G, self.K, self.pw = N, G, K, pw
        self.base = train.UNet3D(w=base_w)
        r = np.arange(-N, N + 1) % G
        lin = (r[:, None, None] * G * G + r[None, :, None] * G + r[None, None, :]).reshape(-1)
        self.register_buffer('lin', torch.from_numpy(lin).long())
        self.refine = nn.ModuleList([nn.Sequential(
            nn.Conv3d(5, w, 3, padding=1), nn.SiLU(), nn.Conv3d(w, w, 3, padding=1), nn.SiLU(),
            nn.Conv3d(w, 1, 3, padding=1)) for _ in range(K)])
        for m in self.refine:
            nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)  # start as identity (no change to the base prediction)
        if pw > 0:
            # dual-domain: a learned periodic 3D CNN acting on the Patterson map itself (real space) in every cycle,
            # input [P, relu(P)] scaled by the origin peak; output = correction to P (zero-init -> plain ReLU projection)
            self.pnet = nn.ModuleList([nn.Sequential(
                nn.Conv3d(2, pw, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                nn.Conv3d(pw, pw, 3, padding=1, padding_mode='circular'), nn.SiLU(),
                nn.Conv3d(pw, pw, 3, padding=2, dilation=2, padding_mode='circular'), nn.SiLU(),
                nn.Conv3d(pw, 1, 3, padding=1, padding_mode='circular')) for _ in range(K)])
            for m in self.pnet:
                nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)

    def set_laue(self, perms):
        """perms: (L, 48, (2N+1)^3) from laue.laue_table; enables Laue symmetrisation when forward gets lid."""
        self.register_buffer('lperm', torch.as_tensor(perms, dtype=torch.long), persistent=False)

    def laue_sym(self, E, use, lid):
        B = E.shape[0]
        idx = self.lperm[lid]                                   # (B, 48, n3)
        e = E.reshape(B, 1, -1).expand(-1, idx.shape[1], -1).gather(2, idx)
        u = use.reshape(B, 1, -1).float().expand(-1, idx.shape[1], -1).gather(2, idx)
        return ((e * u).sum(1) / u.sum(1).clamp(min=1)).view_as(E)

    def patterson_project(self, E, k=0):
        # FFTs always in float32 (also under mixed precision)
        with torch.autocast(device_type=E.device.type, enabled=False):
            B = E.shape[0]; G = self.G; E = E.float()
            g = torch.zeros(B, G ** 3, dtype=E.dtype, device=E.device)
            g[:, self.lin] = E.reshape(B, -1)
            P = torch.fft.fftn(g.view(B, G, G, G), dim=(1, 2, 3)).real
        if self.pw > 0:
            sc = P[:, :1, :1, :1].abs().clamp(min=1e-6)        # origin peak = sum E^2
            h = torch.stack([P / sc, Fn.relu(P) / sc], 1)
            P = Fn.relu(P + self.pnet[k](h)[:, 0].float() * sc)
        else:
            P = Fn.relu(P)
        with torch.autocast(device_type=E.device.type, enabled=False):
            A = torch.fft.ifftn(P.float(), dim=(1, 2, 3)).real.reshape(B, -1)
        return A[:, self.lin].view_as(E)

    def forward(self, x, cond, sg, return_all=False, lid=None):
        known = x[:, 1] > 0.5; use = x[:, 2] > 0.5; Ek = x[:, 0]
        E = ti.predict(self.base, x, cond, sg).float()
        if lid is not None: E = self.laue_sym(E, use, lid)
        E = torch.where(known, Ek, E) * use
        outs = [E]
        for k in range(self.K):
            Ep = Fn.relu(self.patterson_project(E, k))
            h = torch.stack([Ep, E, x[:, 1], x[:, 2], x[:, 3]], 1)
            # residual on the current estimate; the Patterson-projected map is an input feature
            En = Fn.relu(E + self.refine[k](h)[:, 0].float())
            # symmetrise (Friedel) and keep known reflections fixed
            if lid is not None:
                En = self.laue_sym(En, use, lid)
            else:
                En = 0.5 * (En + torch.flip(En, dims=(-3, -2, -1)))
            E = torch.where(known, Ek, En) * use
            outs.append(E)
        return outs if return_all else E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('d'); ap.add_argument('out'); ap.add_argument('cifdir')
    ap.add_argument('--init', default=''); ap.add_argument('--init-full', default=''); ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--K', type=int, default=3); ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--limit-train', type=int, default=0); ap.add_argument('--limit-test', type=int, default=0)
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
    model = Unrolled(N=N, K=a.K)
    if a.init_full:
        # continue from an unrolled model (possibly with fewer cycles; extra cycles start as identity)
        missing, unexpected = model.load_state_dict(torch.load(a.init_full), strict=False)
        print('init_full: missing', len(missing), 'unexpected', len(unexpected), flush=True)
    else:
        model.base.load_state_dict(torch.load(a.init))
    ltr = torch.utils.data.DataLoader(ti.DSI(D, Wz, masks, tr, N, True), batch_size=a.bs, shuffle=True)
    lva = torch.utils.data.DataLoader(ti.DSI(D, Wz, masks, va[:400], N, False), batch_size=a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(ltr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1))
    print('params', sum(p.numel() for p in model.parameters()), flush=True)

    def l1(p, y, m): return (torch.abs(p - y) * m).sum() / m.sum().clamp(min=1)

    def validate():
        model.eval(); tot = np.zeros(a.K + 1); cnt = 0
        with torch.no_grad():
            for x, y, known, use, cond, sg, _ in lva:
                outs = model(x, cond, sg, return_all=True); m = (use & ~known).float()
                for k, o in enumerate(outs): tot[k] += (torch.abs(o - y) * m).sum().item()
                cnt += m.sum().item()
        model.train(); return tot / max(cnt, 1)

    print('val L1 per stage before training', np.round(validate(), 4), flush=True)
    t0 = time.time(); step = 0; hist = []
    for ep in range(a.epochs):
        tot = nb = 0
        for x, y, known, use, cond, sg, _ in ltr:
            outs = model(x, cond, sg, return_all=True); m = (use & ~known).float()
            # weight later stages more
            loss = sum((k + 1) * l1(o, y, m) for k, o in enumerate(outs)) / sum(range(1, len(outs) + 1))
            opt.zero_grad()
            if not torch.isfinite(loss): sched.step(); continue
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += l1(outs[-1], y, m).item(); nb += 1; step += 1
            if step % 100 == 0: print(f'ep {ep} step {step}/{steps} final L1 {tot/nb:.4f} {time.time()-t0:.0f}s', flush=True)
        v = validate(); hist.append({'epoch': ep, 'train_final': tot / max(nb, 1), 'val_per_stage': v.tolist()})
        print(f'== epoch {ep} val L1 per stage {np.round(v, 4)}', flush=True)
        json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
        torch.save(model.state_dict(), os.path.join(a.out, 'model.pt'))

    # ---------------- evaluation (same protocol as train_int.py)
    model.eval(); ds = ti.DSI(D, Wz, masks, te, N, False); rows = []; t0 = time.time()
    with torch.no_grad():
        for c, i in enumerate(te):
            x, y, known, use, cond, sg, I, Wexp = ds.item(i, 0)
            miss = use & ~known
            if miss.sum() == 0 or I[miss].sum() <= 0: continue
            xt, ct, st = torch.from_numpy(x)[None], torch.from_numpy(cond)[None], torch.tensor([sg])
            outs = model(xt, ct, st, return_all=True)
            e0, eK = outs[0][0].numpy(), outs[-1][0].numpy()
            valid = D['valid'][i]; absent = valid & ~use
            I_w = np.where(known, I, Wexp); I_w[~use] = 0
            I_ai = np.where(known, I, e0 * Wexp); I_ai[~use] = 0
            I_un = np.where(known, I, eK * Wexp); I_un[~use] = 0
            I_pw = it.patterson_iterate(I_w, known, valid, absent | ~use, N, 48, a.iters, 'pos')
            r = dict(id=str(D['id'][i]), sg=sg, miss=float(miss.sum() / use.sum()))
            for name, Ip in (('patt(W)', I_pw), ('AI', I_ai), ('unrolled', I_un)):
                r[name + ':R'] = float(np.abs(Ip[miss] - I[miss]).sum() / I[miss].sum())
                r[name + ':corr'] = float(np.corrcoef(Ip[miss], I[miss])[0, 1]) if Ip[miss].std() > 0 and I[miss].std() > 0 else 0.0
            rows.append(r)
            if (c + 1) % 200 == 0: print(f'eval {c+1}/{len(te)} {time.time()-t0:.0f}s', flush=True)
    names = ['patt(W)', 'AI', 'unrolled']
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

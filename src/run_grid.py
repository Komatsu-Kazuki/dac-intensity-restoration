"""Train / evaluate the unrolled network on variable index cubes (|h|,|k|,|l| <= 8, 12 or 16, chosen per structure).
Checkpoints every --ck-steps steps and at the end of each epoch; --resume continues inside an epoch.
usage: python run_grid.py DATA_DIR OUT_DIR --init WEIGHTS.pt [--epochs 8] [--amp] [--resume] [--bench 20] [--eval-only]
"""
import sys, os, json, argparse, time, collections
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, grid_train as gt


def evaluate(model, D, idx, dev, amp, label):
    """R(I) = sum|I_pred - I| / sum I over the unmeasured reflections, mask 0, one structure at a time"""
    model.eval(); rows = []; t = time.time()
    for c, i in enumerate(idx):
        x, y, known, use, cond, sg, A = D.item(int(i), 0); m = A['use'] & ~A['known']
        if m.sum() == 0 or A['I'][m].sum() <= 0: continue
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16 if dev.type == 'cuda' else torch.bfloat16, enabled=amp):
            e = model(torch.from_numpy(x)[None].to(dev), torch.from_numpy(cond)[None].to(dev), torch.tensor([sg], device=dev),
                      lid=model.lid[[int(i)]].to(dev))[0].float().cpu().numpy()
        n = x.shape[-1]; p = D.idx[D.off[i]:D.off[i + 1]].astype(np.int64) + n ** 3 // 2; N = n // 2
        big = np.maximum.reduce([abs(p // (n * n) - N), abs(p // n % n - N), abs(p % n - N)]) > 8
        r = dict(id=str(D.id[i]), split=str(D.split[i]), sg=sg, N=N, miss=float(m.sum() / A['use'].sum()))
        for nm, q in (('wilson', A['W']), ('sparse', x[4].reshape(-1)[p] * A['W']), ('AI', e.reshape(-1)[p] * A['W'])):
            for z, mm in (('', m), ('_in8', m & ~big), ('_out8', m & big)):
                if mm.sum() >= 10 and A['I'][mm].sum() > 0: r[nm + z] = float(abs(q[mm] - A['I'][mm]).sum() / A['I'][mm].sum())
        rows.append(r)
        if (c + 1) % 500 == 0: print(f'eval {label} {c + 1}/{len(idx)} {time.time() - t:.0f}s', flush=True)
    model.train(); return rows


def table(rows):
    g = collections.defaultdict(list)
    for r in rows: g[train.crystal_system(r['sg'])].append(r); g['ALL'].append(r)
    cols = [a + z for z in ('', '_in8', '_out8') for a in ('sparse', 'AI')]
    print('median R(I) of the unmeasured reflections; _in8 / _out8: inside / outside |h|,|k|,|l| <= 8')
    print(f"{'system':13s} {'n':>5s} {'miss':>5s} " + ' '.join(f'{c:>11s}' for c in cols) + '   AI R<0.5')
    for s in ('triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'ALL'):
        if g[s]: print(f"{s:13s} {len(g[s]):5d} {np.mean([r['miss'] for r in g[s]]):5.2f} " + ' '.join(f"{np.median([r[c] for r in g[s] if c in r] or [np.nan]):11.3f}" for c in cols) + f"   {np.mean([r['AI'] < .5 for r in g[s] if 'AI' in r]):8.2f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('d'); ap.add_argument('out'); ap.add_argument('--init', default='')
    ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--amp', action='store_true')
    ap.add_argument('--bs', default='64,24,10', help='batch sizes for N = 8, 12, 16'); ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--eval-only', action='store_true'); ap.add_argument('--bench', type=int, default=0, help='time this many batches of each cube size and stop')
    ap.add_argument('--ck-steps', type=int, default=500); ap.add_argument('--limit-train', type=int, default=0); ap.add_argument('--limit-test', type=int, default=0)
    ap.add_argument('--width', type=int, default=96)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '', flush=True)
    if dev.type == 'cpu': torch.set_num_threads(os.cpu_count())
    torch.manual_seed(0); D = gt.Data(a.d, sparse=not a.bench); kind = np.array([s.split('_')[-1] for s in D.split]); rng = np.random.default_rng(0)
    tr, va = [np.nonzero(kind == s)[0] for s in ('train', 'validation')]
    if a.limit_train: tr = rng.permutation(tr)[:a.limit_train]
    va = rng.permutation(va)[:800 if not a.limit_train else 60]; bs = dict(zip(gt.NS, map(int, a.bs.split(','))))
    print('train', len(tr), {n: int((D.N[tr] == n).sum()) for n in gt.NS}, 'validation', len(va), flush=True)
    model = gt.VarUnrolled(D.hall, K=3, w=32, base_w=a.width, pw=16)
    if a.init: model.load(a.init)
    model.to(dev); ds = gt.DS(D, True); dsv = gt.DS(D, False); btr, bva = gt.Batches(D, tr, bs, True), gt.Batches(D, va, bs, False)
    kw = dict(num_workers=a.workers, pin_memory=dev.type == 'cuda'); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(btr); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1)); scaler = torch.amp.GradScaler('cuda', enabled=a.amp and dev.type == 'cuda')
    dt = torch.float16 if dev.type == 'cuda' else torch.bfloat16; ck = os.path.join(a.out, 'checkpoint.pt')
    l1 = lambda p, y, m: (torch.abs(p - y) * m).sum() / m.sum().clamp(min=1)

    def losses(b):
        x, y, known, use, cond, sg = [t.to(dev, non_blocking=True) for t in b[:6]]
        with torch.autocast(device_type=dev.type, dtype=dt, enabled=a.amp): outs = model(x, cond, sg, return_all=True, lid=model.lid[b[6]].to(dev))
        m = (use & ~known).float(); return [l1(o.float(), y, m) for o in outs]

    def step_(b):
        L = losses(b); loss = sum((k + 1) * l for k, l in enumerate(L)) / sum(range(1, len(L) + 1)); opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        return L[-1].item()

    if a.bench:
        tot = 0; D.q = np.zeros((D.kB.shape[1], len(D.idx)), np.uint8)       # timing only: the sparse input is not needed
        for n in gt.NS:
            g = btr.g[n]; nb = -(-len(g) // bs[n]); it = iter(torch.utils.data.DataLoader(ds, batch_sampler=[g[j * bs[n]:(j + 1) * bs[n]].tolist() for j in range(min(a.bench + 2, nb))], **kw)); t = None
            for c, b in enumerate(it):
                if c == 2: t = time.time()
                step_(b)
            if t is None or c < 2: continue
            s = (time.time() - t) / (c - 1); tot += s * nb
            print(f"|h|<={n}: {s:.2f} s/step, {nb} steps/epoch" + (f', peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB' if dev.type == 'cuda' else ''), flush=True)
        print(f'about {tot / 60:.0f} min per epoch, {tot * a.epochs / 3600:.1f} h for {a.epochs} epochs'); return

    ep0 = skip = 0; hist = []; tot = nb = 0
    if (a.resume or a.eval_only) and os.path.exists(ck):
        s = torch.load(ck, map_location=dev, weights_only=False); model.load_state_dict(s['model']); ep0, skip, hist = s['epoch'], s['done'], s['hist']
        if not a.eval_only:
            if s['steps'] != steps: sys.exit(f"the settings differ from the interrupted run ({s['steps']} steps then, {steps} now)")
            opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched']); scaler.load_state_dict(s['scaler'])
        print('resumed at epoch', ep0, 'step', skip, flush=True)

    def save(ep, done):
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep, done=done, hist=hist, steps=steps), ck + '.tmp'); os.replace(ck + '.tmp', ck)

    if not a.eval_only:
        t0 = time.time(); first = ep0 * len(btr) + skip
        for ep in range(ep0, a.epochs):
            btr.ep = ep; order = list(btr); tot = nb = 0; done = skip
            for b in torch.utils.data.DataLoader(ds, batch_sampler=order[skip:], **kw):
                tot += step_(b); nb += 1; done += 1; sched.step(); g = ep * len(btr) + done
                if g % 100 == 0 or g - first in (10, 30):
                    el = time.time() - t0; print(f'ep {ep} step {g}/{steps} L1 {tot / nb:.4f} {el:.0f}s (about {(steps - g) * el / (g - first) / 60:.0f} min left)', flush=True)
                if done % a.ck_steps == 0: save(ep, done)
            skip = 0; model.eval(); v = {n: [0., 0] for n in gt.NS}
            with torch.no_grad():
                for b in torch.utils.data.DataLoader(dsv, batch_sampler=bva, **kw): n = b[0].shape[-1] // 2; v[n][0] += losses(b)[-1].item() * len(b[6]); v[n][1] += len(b[6])
            model.train(); hist.append(dict(epoch=ep, train=tot / max(nb, 1), val={n: s / max(c, 1) for n, (s, c) in v.items()}, time_s=time.time() - t0)); print('== epoch', ep, hist[-1], flush=True); save(ep + 1, 0)
            torch.save(model.state_dict(), os.path.join(a.out, 'model.pt')); json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
    res = {}
    for s in ('paper_test', 'new_test'):
        idx = np.nonzero(D.split == s)[0]
        if a.limit_test: idx = idx[:a.limit_test]
        if len(idx): res[s] = evaluate(model, D, idx, dev, a.amp, s); print('\n###', s); table(res[s])
    json.dump(res, open(os.path.join(a.out, 'test_results.json'), 'w'))


if __name__ == '__main__':
    main()

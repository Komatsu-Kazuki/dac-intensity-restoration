"""GPU training of the unrolled intensity-completion network (U-Net + K Patterson-feature cycles).

Trains end-to-end (base U-Net included), saves a checkpoint every epoch and can resume after a
disconnect (--resume). Evaluates on the same test split as the CPU runs at the end.

usage:
  python run_gpu.py SHARD_DIR OUT_DIR CIF_DIR [--width 96] [--K 3] [--epochs 10] [--bs 64] [--resume]
  python run_gpu.py ... --eval-only           # only evaluate OUT_DIR/model.pt
"""
import sys, os, json, argparse, time, collections
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train, train_int as ti, train_unroll as tu, intensity as it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('d'); ap.add_argument('out'); ap.add_argument('cifdir')
    ap.add_argument('--width', type=int, default=96, help='U-Net base width (32 = CPU model, ~1.5M params)')
    ap.add_argument('--rwidth', type=int, default=32, help='width of the per-cycle correction CNNs')
    ap.add_argument('--pwidth', type=int, default=0, help='>0: dual-domain model, learned CNN on the Patterson map (width)')
    ap.add_argument('--laue', action='store_true', help='symmetrise predictions by the Laue group of each structure')
    ap.add_argument('--K', type=int, default=3); ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--bs', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--resume', action='store_true')
    ap.add_argument('--amp', action='store_true', help='mixed precision (faster on T4/L4/A100)'); ap.add_argument('--eval-only', action='store_true'); ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--init-full', default='', help='start from a saved unrolled model (same widths)')
    ap.add_argument('--peaks', default='', help='peaks_K4.npz from prep_peaks.py: Patterson peak-model feature as 5th input channel')
    ap.add_argument('--wl', type=float, default=0.4959, help='wavelength of the DAC masks (0.4959 or 0.7107; files from prep_masks/prep_kb/prep_peaks with GENF_WL)')
    ap.add_argument('--limit-train', type=int, default=0); ap.add_argument('--limit-test', type=int, default=0)
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device', dev, torch.cuda.get_device_name(0) if dev.type == 'cuda' else '', flush=True)
    if dev.type == 'cpu': torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, 'args.json'), 'w'), indent=1)

    D = train.load_shards(a.d); N = (D['F'].shape[1] - 1) // 2
    Wz = dict(np.load(os.path.join(a.d, 'wilson.npz')))
    wf = train.wl_files(a.d, len(D['id']), a.wl)
    masks = np.load(wf['masks']); kB = np.load(wf['kB'])
    peaks = None
    if a.peaks:
        z = np.load(a.peaks); peaks = z['q']
        if 'ids' in z.files and not np.array_equal(z['ids'], np.asarray(D['id']).astype(str)):
            sys.exit('peaks file does not match this dataset (structure order differs)')
    if peaks is not None: print('using Patterson peak-model feature', peaks.shape, flush=True)
    keep = train.quality_filter(D, N) & Wz['ok']
    rng = np.random.default_rng(0); perm = rng.permutation(np.nonzero(keep)[0]); n = len(perm)
    nte = max(1, n // 20); te, va, tr = perm[:nte], perm[nte:2 * nte], perm[2 * nte:]
    if a.limit_train: tr = tr[:a.limit_train]
    if a.limit_test: te = te[:a.limit_test]

    model = tu.Unrolled(N=N, K=a.K, w=a.rwidth, base_w=a.width, pw=a.pwidth)
    lid_all = None
    if a.laue:
        import laue
        lid_np, perms = laue.laue_table(D['hall'], N); model.set_laue(perms)
        lid_all = torch.from_numpy(lid_np); print('Laue symmetrisation:', perms.shape[0], 'classes', flush=True)
    model = model.to(dev)
    L = (lambda ii: lid_all[ii].to(dev)) if a.laue else (lambda ii: None)
    print('params', sum(p.numel() for p in model.parameters()), flush=True)
    ck = os.path.join(a.out, 'checkpoint.pt')

    if not a.eval_only:
        mk = lambda idx, tr_: torch.utils.data.DataLoader(
            ti.DSI(D, Wz, masks, idx, N, tr_, kB=kB, peaks=peaks), batch_size=a.bs, shuffle=tr_,
            num_workers=a.workers, pin_memory=dev.type == 'cuda', persistent_workers=a.workers > 0)
        ltr, lva = mk(tr, True), mk(va[:800], False)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        steps = a.epochs * len(ltr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1))
        start_ep, hist = 0, []
        if a.resume and os.path.exists(ck):
            s = torch.load(ck, map_location=dev)
            if s['sched'].get('total_steps') != steps:
                sys.exit(f"--epochs must match the interrupted run (checkpoint total_steps={s['sched'].get('total_steps')}, now {steps})")
            model.load_state_dict(s['model']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched'])
            start_ep, hist = s['epoch'] + 1, s['hist']
            print('resumed from epoch', s['epoch'], flush=True)
        elif a.init_full:
            print('init_full', model.load_state_dict(torch.load(a.init_full, map_location=dev), strict=False), flush=True)

        def l1(p, y, m): return (torch.abs(p - y) * m).sum() / m.sum().clamp(min=1)

        def validate():
            model.eval(); tot = np.zeros(a.K + 1); cnt = 0
            with torch.no_grad():
                for x, y, known, use, cond, sg, ii in lva:
                    x, y, known, use, cond, sg = [t.to(dev, non_blocking=True) for t in (x, y, known, use, cond, sg)]
                    outs = model(x, cond, sg, return_all=True, lid=L(ii)); m = (use & ~known).float()
                    for k, o in enumerate(outs): tot[k] += (torch.abs(o - y) * m).sum().item()
                    cnt += m.sum().item()
            model.train(); return tot / max(cnt, 1)

        amp_dtype = torch.float16 if dev.type == 'cuda' else torch.bfloat16
        scaler = torch.amp.GradScaler('cuda', enabled=a.amp and dev.type == 'cuda')
        t0 = time.time(); step = start_ep * len(ltr)
        for ep in range(start_ep, a.epochs):
            tot = nb = 0
            for x, y, known, use, cond, sg, ii in ltr:
                x, y, known, use, cond, sg = [t.to(dev, non_blocking=True) for t in (x, y, known, use, cond, sg)]
                with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=a.amp):
                    outs = model(x, cond, sg, return_all=True, lid=L(ii))
                outs = [o.float() for o in outs]; m = (use & ~known).float()
                loss = sum((k + 1) * l1(o, y, m) for k, o in enumerate(outs)) / sum(range(1, len(outs) + 1))
                opt.zero_grad()
                if not torch.isfinite(loss): sched.step(); continue
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
                tot += l1(outs[-1], y, m).item(); nb += 1; step += 1
                if step % 100 == 0 or step - start_ep * len(ltr) in (10, 30):
                    el = time.time() - t0; done = step - start_ep * len(ltr)
                    print(f'ep {ep} step {step}/{steps} final L1 {tot/nb:.4f} {el:.0f}s ({el/max(done,1):.2f} s/step, about {(steps-step)*el/max(done,1)/60:.0f} min of training left)', flush=True)
            v = validate()
            hist.append({'epoch': ep, 'train_final': tot / max(nb, 1), 'val_per_stage': v.tolist(), 'time_s': time.time() - t0})
            print(f'== epoch {ep} val L1 per stage {np.round(v, 4)}  ({time.time()-t0:.0f}s)', flush=True)
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'epoch': ep, 'hist': hist}, ck)
            torch.save(model.state_dict(), os.path.join(a.out, 'model.pt'))
            json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
    else:
        model.load_state_dict(torch.load(os.path.join(a.out, 'model.pt'), map_location=dev))

    # ---------------- evaluation (same protocol as train_int.py / train_unroll.py)
    model.eval(); ds = ti.DSI(D, Wz, masks, te, N, False, kB=kB, peaks=peaks); rows = []; t0 = time.time()
    with torch.no_grad():
        for c, i in enumerate(te):
            x, y, known, use, cond, sg, I, Wexp = ds.item(i, 0)
            miss = use & ~known
            if miss.sum() == 0 or I[miss].sum() <= 0: continue
            outs = model(torch.from_numpy(x)[None].to(dev), torch.from_numpy(cond)[None].to(dev),
                         torch.tensor([sg]).to(dev), return_all=True, lid=L(torch.tensor([int(i)])))
            e0, eK = outs[0][0].cpu().numpy(), outs[-1][0].cpu().numpy()
            valid = D['valid'][i]; absent = valid & ~use
            I_w = np.where(known, I, Wexp); I_w[~use] = 0
            I_ai = np.where(known, I, e0 * Wexp); I_ai[~use] = 0
            I_un = np.where(known, I, eK * Wexp); I_un[~use] = 0
            I_pw = it.patterson_iterate(I_w, known, valid, absent | ~use, N, 48, a.iters, 'pos')
            r = dict(id=str(D['id'][i]), sg=sg, miss=float(miss.sum() / use.sum()))
            I_pk = np.where(known, I, x[4] * Wexp); I_pk[~use] = 0
            for name, Ip in (('patt(W)', I_pw), ('peak', I_pk), ('AI', I_ai), ('unrolled', I_un)):
                r[name + ':R'] = float(np.abs(Ip[miss] - I[miss]).sum() / I[miss].sum())
                r[name + ':corr'] = float(np.corrcoef(Ip[miss], I[miss])[0, 1]) if Ip[miss].std() > 0 and I[miss].std() > 0 else 0.0
            rows.append(r)
            if (c + 1) % 200 == 0: print(f'eval {c+1}/{len(te)} {time.time()-t0:.0f}s', flush=True)
    names = ['patt(W)', 'peak', 'AI', 'unrolled']
    g = collections.defaultdict(list)
    for r in rows: g[train.crystal_system(r['sg'])].append(r)
    g['ALL'] = rows; summary = {}
    for metric, agg, label in (('R', np.median, 'R(I) on missing, median (lower=better; 0-fill = 1.0)'),
                               ('corr', np.mean, 'corr(I) on missing, mean (higher=better)'),
                               ('R<0.5', None, 'fraction of structures with R(I) < 0.5')):
        print('\n' + label)
        print(f"{'system':13s} {'n':>4s} {'miss':>5s} " + ' '.join(f'{n:>9s}' for n in names))
        for k in ['triclinic', 'monoclinic', 'orthorhombic', 'tetragonal', 'trigonal', 'hexagonal', 'cubic', 'ALL']:
            rs = g.get(k, [])
            if not rs: continue
            if metric == 'R<0.5':
                vals = [float(np.mean([r[f'{n}:R'] < 0.5 for r in rs])) for n in names]
            else:
                vals = [float(agg([r[f'{n}:{metric}'] for r in rs])) for n in names]
            summary.setdefault(k, {'n': len(rs)}).update({f'{n}:{metric}': v for n, v in zip(names, vals)})
            print(f"{k:13s} {len(rs):4d} {np.mean([r['miss'] for r in rs]):5.2f} " + ' '.join(f'{v:9.3f}' for v in vals))
    json.dump({'summary': summary, 'rows': rows, 'args': vars(a)}, open(os.path.join(a.out, 'test_results.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

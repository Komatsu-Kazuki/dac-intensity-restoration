"""R(I) of the U-Net stage E(0) and of the final output E(3); MEM for the structures listed as missing it.
usage: python grid_stage.py DATA_DIR SPLIT MODEL OUT.json [MEM_IDS.json]"""
import os; os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid_train as gt, grid_sparse as gs, grid_cf as gc, laue
D = M = None; MEM = set()


def job(i):
    global M
    torch.set_num_threads(1); i = int(i); a, b = D.off[i], D.off[i + 1]; N = int(D.N[i])
    x, _, _, _, c, sg, A = D.item(i, 0, gs.run_batch(D, [i], 0)[0]); I, W, use = A['I'], A['W'], A['use']; ms = use & ~A['known']; r = dict(id=str(D.id[i]), sg=int(D.sg[i]), N=N, vol=0., miss=float(2 * ms.sum() / (2 * use.sum() - 1)), nmiss=int(ms.sum()))
    if ms.sum() == 0 or I[ms].sum() <= 0: return r
    if M is None: M = gt.VarUnrolled(None, K=3, w=32, base_w=96, pw=16); M.load(sys.argv[3]); M.eval()
    _, p = laue.laue_table([str(D.hall[i])], N); setattr(M, f'lperm{N}', torch.from_numpy(p.astype(np.int32))); li = D.idx[a:b].astype(np.int64) + (2 * N + 1) ** 3 // 2
    with torch.no_grad(): E = M(torch.from_numpy(x)[None], torch.from_numpy(c)[None], torch.tensor([sg]), return_all=True, lid=torch.tensor([0]))
    R = lambda v: float(np.abs(v - I)[ms].sum() / I[ms].sum()); f = lambda e: e.numpy().reshape(-1)[li] * W
    r.update(sparse=R(f(torch.from_numpy(x[4]))), unet=R(f(E[0][0])), net=R(f(E[-1][0])))
    if r['id'] in MEM: r['mem'] = R(gc.mem(I, A['known'] & use, I[0], gc.gridpos(N, 0, li), {8: 48, 12: 64, 16: 80}[N]))
    return r


if __name__ == '__main__':
    from multiprocessing import Pool
    D = gt.Data(sys.argv[1], sparse=False); J = np.nonzero(D.split == sys.argv[2])[0]; MEM = set(json.load(open(sys.argv[5]))) if len(sys.argv) > 5 else set(); R = json.load(open(sys.argv[4] + '.part')) if os.path.exists(sys.argv[4] + '.part') else []; dn = {r['id'] for r in R}; J = [int(j) for j in J if str(D.id[j]) not in dn]; t = time.time()
    with Pool(4) as p:
        for r in p.imap_unordered(job, J, 4):
            R.append(r)
            if len(R) % 40 == 0: json.dump(R, open(sys.argv[4] + '.tmp', 'w')); os.replace(sys.argv[4] + '.tmp', sys.argv[4] + '.part'); print(len(R), len(J), int(time.time() - t), flush=True)
    json.dump(R, open(sys.argv[4], 'w')); print('done', len(R))

"""DAC masks for the test split at several opening half-angles (same crystal orientation per structure as
mask 0 of the training masks: seed 1000+i).  -> SHARD_DIR/masks_test_a<angle>.npy (n, 1, bytes); non-test rows empty.
usage: [GENF_WL=0.7107] python prep_masks_angles.py SHARD_DIR 25 35 45 60   (non-default wl -> masks_test_a<angle>_wl<wl>.npy)"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train
from multiprocessing import Pool

d = sys.argv[1]; angles = [float(x) for x in sys.argv[2:]]
D = train.load_shards(d); N = (D['F'].shape[1] - 1) // 2
Wz = dict(np.load(os.path.join(d, 'wilson.npz')))
keep = train.quality_filter(D, N) & Wz['ok']
perm = np.random.default_rng(0).permutation(np.nonzero(keep)[0]); te = perm[:len(perm) // 20]
n = len(D['id'])
wl = float(os.environ.get('GENF_WL', 0.4959)); wt = '' if abs(wl - 0.4959) < 1e-6 else f'_wl{wl:g}'
for a in angles:
    out_f = os.path.join(d, f'masks_test_a{a:g}{wt}.npy')
    if os.path.exists(out_f): continue
    jobs = [(i, D['cell'][i], D['hall'][i], D['valid'][i], N, 1, wl, a, 1000 + i) for i in te]
    out = np.zeros((n, 1, ((2 * N + 1) ** 3 + 7) // 8), np.uint8); t = time.time()
    with Pool(2) as p:
        for i, r in p.imap_unordered(train._masks_for, jobs, chunksize=16): out[i] = r
    np.save(out_f, out); print(f'angle {a}: {time.time()-t:.0f}s', flush=True)

"""Dataset, model wrapper and samplers for variable index cubes (see grid_data.py)."""
import os, glob, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_unroll as tu, laue, xtal
from grid_data import stol2, PER_REFL, NS

NG = {8: 32, 12: 48, 16: 64}           # Patterson grid of the network for each cube


class Data:
    def __init__(self, d, sparse=True):
        zs = [np.load(f) for f in sorted(glob.glob(os.path.join(d, 'shard_[0-9][0-9][0-9][0-9].npz')))]
        for k in PER_REFL: setattr(self, k, np.concatenate([z[k] for z in zs]))
        base = np.cumsum([0] + [len(z['idx']) for z in zs])
        self.off = np.concatenate([z['off'][:-1] + b for z, b in zip(zs, base)] + [[base[-1]]]).astype(np.int64)
        for k in ('id', 'sg', 'hall', 'N', 'cell', 'kB', 'split'): setattr(self, k, np.concatenate([z[k] for z in zs]))
        self.q = None
        if sparse:
            fs = sorted(glob.glob(os.path.join(d, 'sparse_[0-9][0-9][0-9][0-9].npy')))
            if len(fs) != len(zs): raise SystemExit(f'sparse feature files {len(fs)} != shards {len(zs)}: run grid_sparse.py first')
            self.q = np.concatenate([np.load(f) for f in fs], axis=1)
            assert self.q.shape[1] == base[-1]

    def __len__(self): return len(self.id)

    def cube(self, i, v, fill=0.0, dtype=np.float32):
        """half-space values of structure i -> full cube (Friedel symmetric)"""
        n = 2 * int(self.N[i]) + 1; c = n ** 3 // 2; o = np.full(n ** 3, fill, dtype); p = self.idx[self.off[i]:self.off[i + 1]].astype(np.int64)
        o[c + p] = v; o[c - p] = v
        return o.reshape(n, n, n)

    def item(self, i, k, q=None):
        a, b = self.off[i], self.off[i + 1]; N = int(self.N[i]); cell = self.cell[i]
        hkl = xtal.hkl_cube(N); s2c = stol2(cell, hkl.reshape(-1, 3)).reshape(hkl.shape[:3])
        s2 = s2c.reshape(-1)[len(s2c.reshape(-1)) // 2 + self.idx[a:b].astype(np.int64)]
        I = self.I[a:b].astype(np.float64); W0 = self.W0[a:b].astype(np.float64); use = ~self.absent[a:b] & (W0 > 0)
        known = (self.known[a:b] >> k & 1).astype(bool); kk, B = map(float, self.kB[i, k])
        W = kk * W0 * np.exp(-2 * B * s2); E2 = np.clip(np.where(use & (W > 0), I / np.maximum(W, 1e-12), 0), 0, 50)
        q = self.q[k, a:b] if q is None else q
        sp = np.expm1(q.astype(np.float32) / 40) * use; C = lambda v: self.cube(i, v)
        x = np.stack([C(E2 * known), C(known), C(use), (np.sqrt(s2c) * 2).astype(np.float32), C(sp)])
        cond = np.r_[cell[:3] / 10, np.cos(np.radians(cell[3:])), B / 10].astype(np.float32)
        return x, C(E2), self.cube(i, known, 0, bool), self.cube(i, use, 0, bool), cond, int(self.sg[i]), dict(I=I, W=W, known=known, use=use, s2=s2)


class DS(torch.utils.data.Dataset):
    def __init__(self, D, train_): self.D, self.train = D, train_
    def __len__(self): return len(self.D)
    def __getitem__(self, i):
        k = int(torch.randint(self.D.kB.shape[1], (1,))) if self.train else 0
        return self.D.item(i, k)[:6] + (i,)


class Batches(torch.utils.data.Sampler):
    """batches holding a single cube size; bs = {N: batch size}"""
    def __init__(self, D, idx, bs, shuffle, seed=0):
        self.g = {n: np.asarray([i for i in idx if D.N[i] == n]) for n in NS}; self.bs, self.sh, self.seed, self.ep = bs, shuffle, seed, 0
    def __len__(self): return sum(-(-len(v) // self.bs[n]) for n, v in self.g.items())
    def __iter__(self):
        r = np.random.default_rng((self.seed, self.ep)); out = []
        for n, v in self.g.items():
            v = r.permutation(v) if self.sh else v
            out += [v[j:j + self.bs[n]].tolist() for j in range(0, len(v), self.bs[n])]
        if self.sh: out = [out[j] for j in r.permutation(len(out))]
        self.ep += 1
        return iter(out)


class VarUnrolled(tu.Unrolled):
    """tu.Unrolled with the index cube chosen per batch; the weights do not depend on the cube size."""
    def __init__(self, halls=None, **kw):
        super().__init__(N=8, G=32, **kw)
        del self._buffers['lin']
        for N, G in NG.items():
            r = np.arange(-N, N + 1) % G
            lin = (r[:, None, None] * G * G + r[None, :, None] * G + r[None, None, :]).reshape(-1)
            self.register_buffer(f'lin{N}', torch.from_numpy(lin).long(), persistent=False)
        self.lid = None
        if halls is not None:
            for N in NG:
                lid, p = laue.laue_table(halls, N); self.register_buffer(f'lperm{N}', torch.from_numpy(p.astype(np.int32)), persistent=False)
            self.lid = torch.from_numpy(lid)
    def load(self, f, dev='cpu'):
        sd = torch.load(f, map_location=dev, weights_only=True); sd.pop('lin', None); self.load_state_dict(sd, strict=True)
    @property
    def lin(self): return getattr(self, f'lin{self.N}')
    def laue_sym(self, E, use, lid):
        B = E.shape[0]; idx = getattr(self, f'lperm{self.N}')[lid].long(); m = idx.shape[1]; e = E.reshape(B, -1); u = use.reshape(B, -1).float()
        s = torch.zeros_like(e); n = torch.zeros_like(u); eu = e * u
        for j in range(m): s = s + eu.gather(1, idx[:, j]); n = n + u.gather(1, idx[:, j])
        return (s / n.clamp(min=1)).view_as(E)
    def forward(self, x, cond, sg, return_all=False, lid=None):
        self.N = (x.shape[-1] - 1) // 2; self.G = NG[self.N]
        return super().forward(x, cond, sg, return_all, lid)

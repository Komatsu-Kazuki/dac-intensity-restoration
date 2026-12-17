"""Laue-group symmetrisation of intensities on the hkl cube.

laue_table(halls, N) -> (lid per structure, perms (L, 48, (2N+1)^3) int64)
perms[l, j] maps every cube position to the position of its j-th Laue-equivalent reflection (rotations of the
space group plus inversion, translations ignored); the group is cycled to fill 48 rows so a plain mean over
rows is the group average.  Equivalents that fall outside the cube map to the reflection itself.
"""
import numpy as np, gemmi


def _rotations(hall):
    ops = gemmi.symops_from_hall(hall)
    rots = set()
    for op in ops.sym_ops:
        r = tuple(map(tuple, (np.array(op.rot) // gemmi.Op.DEN).tolist()))
        rots.add(r)
        rots.add(tuple(map(tuple, (-np.array(r)).tolist())))
    return frozenset(rots)


def laue_table(halls, N):
    keys, lid = {}, np.zeros(len(halls), np.int64)
    cache = {}
    for i, h in enumerate(halls):
        h = str(h)
        if h not in cache: cache[h] = _rotations(h)
        k = cache[h]
        if k not in keys: keys[k] = len(keys)
        lid[i] = keys[k]
    r = np.arange(-N, N + 1); n = 2 * N + 1
    H = np.stack(np.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3)
    perms = np.zeros((len(keys), 48, n ** 3), np.int64)
    for k, l in keys.items():
        rows = []
        for R in sorted(k):
            Hp = H @ np.array(R)                      # h' = h R  (row vector times rotation)
            ok = np.all(np.abs(Hp) <= N, axis=1)
            idx = ((Hp[:, 0] + N) * n + (Hp[:, 1] + N)) * n + (Hp[:, 2] + N)
            rows.append(np.where(ok, idx, np.arange(n ** 3)))
        assert 48 % len(rows) == 0, len(rows)
        perms[l] = np.array(rows * (48 // len(rows)))
    return lid, perms

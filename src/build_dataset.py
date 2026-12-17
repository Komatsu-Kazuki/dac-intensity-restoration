"""Build training shards from a folder of CIFs.

usage: python build_dataset.py CIF_DIR OUT_DIR [--N 8] [--dmin 0.8] [--shard 2000] [--limit 0]

Each shard (npz) holds, per structure:
  F      complex64 (2N+1)^3   complex structure factors on the hkl index cube (0 beyond dmin)
  valid  bool      (2N+1)^3   inside the resolution sphere
  cell   float32   6          a b c alpha beta gamma
  sg     int16                space-group number;  hall: str  Hall symbol (exact setting)
  id     str                  COD id (file stem)
DAC masks are generated on the fly at training time (random orientation per epoch).
"""
import argparse, sys, os, glob, json, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cif_dir'); ap.add_argument('out_dir')
    ap.add_argument('--N', type=int, default=8); ap.add_argument('--dmin', type=float, default=0.8)
    ap.add_argument('--shard', type=int, default=2000); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-sites', type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.cif_dir, '*.cif')))
    if a.limit: files = files[:a.limit]
    buf = {k: [] for k in ['F', 'valid', 'cell', 'sg', 'hall', 'id']}
    log = {'ok': 0, 'skipped': {}}
    shard_i = 0

    def flush():
        nonlocal shard_i, buf
        if not buf['id']: return
        np.savez_compressed(os.path.join(a.out_dir, f'shard_{shard_i:04d}.npz'),
                            F=np.stack(buf['F']).astype(np.complex64), valid=np.stack(buf['valid']),
                            cell=np.array(buf['cell'], np.float32), sg=np.array(buf['sg'], np.int16),
                            hall=np.array(buf['hall']), id=np.array(buf['id']))
        shard_i += 1
        buf = {k: [] for k in buf}

    for i, f in enumerate(files):
        sid = os.path.splitext(os.path.basename(f))[0]
        try:
            s = xtal.load_structure(f)
            if s.spacegroup is None:
                raise ValueError('no space group')
            if len(s.sites) == 0:
                raise ValueError('no sites')
            if len(s.get_all_unit_cell_sites()) > a.max_sites:
                raise ValueError('too many sites')
            F, valid = xtal.compute_F_grid(s, a.N, a.dmin)
            if not np.isfinite(F).all():
                raise ValueError('non-finite F')
            c = s.cell
            buf['F'].append(F); buf['valid'].append(valid)
            buf['cell'].append([c.a, c.b, c.c, c.alpha, c.beta, c.gamma])
            buf['sg'].append(s.spacegroup.number); buf['hall'].append(s.spacegroup.hall); buf['id'].append(sid)
            log['ok'] += 1
        except Exception as e:
            log['skipped'][sid] = str(e)[:200]
        if len(buf['id']) >= a.shard: flush()
        if (i + 1) % 500 == 0: print(f'{i+1}/{len(files)} ok={log["ok"]}', flush=True)
    flush()
    json.dump(log, open(os.path.join(a.out_dir, 'build_log.json'), 'w'), indent=1)
    print('done', log['ok'], 'ok,', len(log['skipped']), 'skipped')


if __name__ == '__main__':
    main()

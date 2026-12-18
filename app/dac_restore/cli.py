"""Command-line version of the restoration (same pipeline as the GUI).

usage: python restore_cli.py DATA.hkl INFO.(cif|ins|res) [-m MODEL.pt] [-o OUT.hkl] [--dmin 0] [--sigma-rel 0.3]
       [--sigma-abs -1] [--batch 0] [--restored-only] [--feature auto|sparse|peak] [--laue auto|on|off] [--Z Z]
"""
import os, argparse
from . import fileio, core
from .core import DEFAULT_MODEL


def main(argv=None):
    ap = argparse.ArgumentParser(description='Restore DAC-missing reflections of a SHELX HKLF 4 file.')
    ap.add_argument('hkl'); ap.add_argument('info', help='.cif or .ins/.res with cell, space group and composition')
    ap.add_argument('-m', '--model', default=DEFAULT_MODEL); ap.add_argument('-o', '--out', default='')
    ap.add_argument('--dmin', type=float, default=0.0, help='restore down to this d (A); 0 = resolution of the data (>= 0.8)')
    ap.add_argument('--sigma-rel', type=float, default=0.3); ap.add_argument('--sigma-abs', type=float, default=-1.0)
    ap.add_argument('--batch', type=int, default=0, help='batch number for restored reflections (0 = none)')
    ap.add_argument('--restored-only', action='store_true'); ap.add_argument('--Z', type=float, default=None)
    ap.add_argument('--feature', default='auto', choices=['auto', 'sparse', 'peak'])
    ap.add_argument('--laue', default='auto', choices=['auto', 'on', 'off']); ap.add_argument('--device', default='auto')
    a = ap.parse_args(argv)
    out = a.out or os.path.splitext(a.hkl)[0] + '_restored.hkl'
    data = fileio.read_hklf4(a.hkl)
    print(f'{len(data.I)} reflections read from {a.hkl}')
    info = fileio.read_crystal_info(a.info, a.Z)
    for n in info.notes: print('  ' + n)
    opt = core.Options(feature=a.feature, laue=a.laue, dmin_out=a.dmin, sigma_rel=a.sigma_rel, sigma_abs=a.sigma_abs,
                       batch_restored=a.batch, include_measured=not a.restored_only, device=a.device)
    res = core.restore(data, info, a.model, opt)
    core.write_outputs(res, out, info=info, data_path=a.hkl, model_path=a.model)


if __name__ == '__main__':
    main()

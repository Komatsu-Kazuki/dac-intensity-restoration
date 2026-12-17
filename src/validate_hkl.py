"""Compare observed intensities in COD .hkl files with |Fcalc|^2 from the matching CIF.

usage: python validate_hkl.py CIF_DIR HKL_DIR OUT.csv
Writes per-entry: id, n_refl, R(F^2), R1-like on F for Fo^2 > 2 sigma, and the R1 reported in the CIF.
Low values (similar to the reported R1) mean our F calculation reproduces the refined model.
"""
import sys, os, glob, csv
import numpy as np
import gemmi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtal

F2_TAGS = ['_refln_F_squared_meas', '_refln.F_squared_meas']
SIG_TAGS = ['_refln_F_squared_sigma', '_refln.F_squared_sigma']
F_TAGS = ['_refln_F_meas', '_refln.F_meas']


def read_hkl(path):
    doc = gemmi.cif.read(path)
    for b in doc:
        h = b.find_values('_refln_index_h')
        if len(h) == 0:
            continue
        k = b.find_values('_refln_index_k'); l = b.find_values('_refln_index_l')
        hkl = np.array([[int(x) for x in h], [int(x) for x in k], [int(x) for x in l]]).T
        for tags, kind in ((F2_TAGS, 'F2'), (F_TAGS, 'F')):
            for t in tags:
                v = b.find_values(t)
                if len(v):
                    obs = np.array([gemmi.cif.as_number(x) for x in v])
                    sig = None
                    for st in SIG_TAGS:
                        sv = b.find_values(st)
                        if len(sv): sig = np.array([gemmi.cif.as_number(x) for x in sv])
                    if kind == 'F': obs = obs ** 2
                    return hkl, obs, sig
    return None


def reported_r1(cif_path):
    try:
        b = gemmi.cif.read(cif_path).sole_block()
        for t in ('_refine_ls_R_factor_gt', '_refine_ls_R_factor_obs', '_refine_ls_R_factor_all'):
            v = b.find_value(t)
            if v: return gemmi.cif.as_number(v)
    except Exception:
        pass
    return float('nan')


def main(cif_dir, hkl_dir, out):
    rows = []
    for hp in sorted(glob.glob(os.path.join(hkl_dir, '*.hkl'))):
        sid = os.path.splitext(os.path.basename(hp))[0]
        cp = os.path.join(cif_dir, sid + '.cif')
        if not os.path.exists(cp):
            continue
        try:
            r = read_hkl(hp)
            if r is None: raise ValueError('no refln loop')
            hkl, fo2, sig = r
            s = xtal.load_structure(cp)
            calc = gemmi.StructureFactorCalculatorX(s.cell)
            fc2 = np.array([abs(calc.calculate_sf_from_small_structure(s, list(map(int, x)))) ** 2 for x in hkl])
            ok = np.isfinite(fo2)
            k = (fo2[ok] * fc2[ok]).sum() / (fc2[ok] ** 2).sum()
            rf2 = np.abs(fo2[ok] - k * fc2[ok]).sum() / np.abs(fo2[ok]).sum()
            gt = ok & ((fo2 > 2 * sig) if sig is not None else ok)
            fo = np.sqrt(np.clip(fo2[gt], 0, None)); fc = np.sqrt(k * fc2[gt])
            r1 = np.abs(fo - fc).sum() / fo.sum()
            rows.append([sid, int(ok.sum()), round(rf2, 4), round(r1, 4), reported_r1(cp)])
        except Exception as e:
            rows.append([sid, 0, '', '', f'error: {str(e)[:100]}'])
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['id', 'n_refl', 'R_F2', 'R1_calc', 'R1_reported']); w.writerows(rows)
    good = [r for r in rows if r[1]]
    if good:
        print('entries', len(good), 'median R1_calc', np.median([r[3] for r in good]),
              'median R1_reported', np.nanmedian([r[4] for r in good if isinstance(r[4], float)]))


if __name__ == '__main__':
    main(*sys.argv[1:4])

"""Add local file paths to a structure list of data/: writes the LIST.csv used by the grid_*, phasing* and run_grid scripts.
usage: python make_list.py ../data/lists/NAME.csv CIF_DIR OUT.csv [--hkl HKL_DIR]"""
import argparse, csv, os
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('list'); ap.add_argument('cifdir'); ap.add_argument('out'); ap.add_argument('--hkl', default=''); a = ap.parse_args()
R = list(csv.DictReader(open(a.list))); miss = 0
for r in R:
    r['path'] = os.path.join(a.cifdir, r['cod_id'] + '.cif'); miss += not os.path.exists(r['path'])
    if a.hkl: r['hkl'] = os.path.join(a.hkl, r['cod_id'] + '.hkl')
with open(a.out, 'w', newline='') as f: w = csv.DictWriter(f, list(R[0])); w.writeheader(); w.writerows(R)
print(len(R), 'structures,', miss, 'CIF files not found')

"""Selection and split of the additional structures with cell volumes of 600-1500 A^3, made before any calculation:
compounds (formula, space group) stay in one subset, compounds that occur in the test or validation set of the smaller
structures are left out, longest edge <= 16 A, <= 400 atoms per cell.
usage: python select_large_cells.py SMALL_LIST.csv CIF_DIR OUT.csv      (SMALL_LIST.csv: cod_id, path, seed, split)"""
import glob,os,csv,sys,hashlib,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));import xtal
from multiprocessing import Pool
def key(p):
    try:
        s=xtal.load_structure(p);c=s.cell
        if s.spacegroup is None or not s.sites:return None
        cnt=collections.Counter()
        for a in s.sites:
            if a.element.name!='H':cnt[a.element.name]+=a.occ
        n=sum(cnt.values()) or 1;return os.path.basename(p)[:-4],s.spacegroup.number,' '.join(f'{e}{v/n:.3f}' for e,v in sorted(cnt.items())),c.volume,max(c.a,c.b,c.c),min(c.a,c.b,c.c),len(s.get_all_unit_cell_sites())
    except Exception:return None
if __name__=='__main__':
    old=list(csv.DictReader(open(sys.argv[1])))
    with Pool(4) as p:
        O={k[1:3] for k in p.map(key,[r['path'] for r in old if r['split']!='paper_train'],32) if k}
        K=[k for k in p.map(key,sorted(glob.glob(os.path.join(sys.argv[2],'*.cif'))),32)]
    n=len(K);K=[k for k in K if k and 600<=k[3]<=1500 and k[4]<=16 and k[5]>=2 and k[6]<=400];m=len(K);K=[k for k in K if k[1:3] not in O]
    rows=[]
    for k in K:
        u=int(hashlib.md5(f'{k[1]}|{k[2]}'.encode()).hexdigest()[:8],16)/2**32
        rows.append(dict(cod_id=k[0],path=os.path.join(sys.argv[2],k[0]+'.cif'),seed=1000+int(k[0]),split='new_test' if u<.1 else 'new_validation' if u<.15 else 'new_train'))
    print('downloaded',n,'size ok',m,'after removing compounds of the paper test/validation sets',len(K),collections.Counter(r['split'] for r in rows))
    w=csv.DictWriter(open(sys.argv[3],'w'),rows[0]);w.writeheader();w.writerows(rows)

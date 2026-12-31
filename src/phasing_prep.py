"""Cache for phasing.py, one file per structure: amplitudes (true, network, sparse), masks, atoms, reference phases.
usage: [CACHE=dir] python phasing_prep.py LIST.csv MODEL.pt [angle] [workers]
LIST.csv: cod_id, path, seed; with a column hkl the measured intensities of that file are used."""
import os; os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,csv,functools,time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,torch,gemmi
import xtal,train,laue,grid_data as gd,grid_train as gt,grid_sparse as gs,grid_cf as gc
torch.set_num_threads(1); M=None; MODEL=sys.argv[2]; ANG=float(sys.argv[3]) if len(sys.argv)>3 else 35.; CACHE=os.environ.get('CACHE','cache'); DAC=gd.dac_measured
def job(r):
    global M; torch.set_num_threads(1); sid,path,seed=r['cod_id'],r['path'],int(r['seed']); out=os.path.join(CACHE,f'{sid}_{ANG:g}.npz')
    if os.path.exists(out) or not os.path.exists(r.get('hkl') or path): return
    try:
        gd.dac_measured=functools.partial(DAC,alpha=ANG,wl=.7107); rec=gd.make(path,sid,seed,1); meas=np.ones(len(rec['I']),bool); rf2=0.
        if r.get('hkl'): Io,meas,rf2=gc.expand_obs(r['hkl'],rec); rec['known']=(rec['known'].astype(bool)&meas).astype(np.uint8); rec['I']=np.where(rec['absent'],0,Io).astype(np.float32); H_=gd.half_hkl(rec['N'])[rec['idx']]; s2_=gd.stol2(rec['cell'],H_); q_=(rec['known']>0)&~rec['absent']&(rec['W0']>0)&(s2_>0); rec['kB']=np.array([gd.ti.fit_kB(*(np.r_[v,v] for v in(rec['I'],rec['W0'],s2_,q_)))],np.float32)
        D=gc.One(rec); N=rec['N']
        x,_,_,_,cond,sg,A=D.item(0,0,gs.run_batch(D,[0],0)[0]); I,W,known,use=A['I'],np.maximum(A['W'],1e-12),A['known'],A['use']
        if M is None: M=gt.VarUnrolled(None,K=3,w=32,base_w=96,pw=16); M.load(MODEL); M.eval()
        _,p=laue.laue_table([rec['hall']],N); setattr(M,f'lperm{N}',torch.from_numpy(p.astype(np.int32)))
        with torch.no_grad(): e=M(torch.from_numpy(x)[None],torch.from_numpy(cond)[None],torch.tensor([sg]),lid=torch.tensor([0]))[0].numpy().reshape(-1)
        li=rec['idx'].astype(np.int64)+(2*N+1)**3//2; h=gc.gridpos(N,0,li); E2=np.clip(np.where(use,I/W,0),0,50)
        st=xtal.load_structure(path); calc=gemmi.StructureFactorCalculatorX(st.cell); ph=np.angle([calc.calculate_sf_from_small_structure(st,v) for v in h.T.tolist()])
        S=st.get_all_unit_cell_sites(); c=st.cell
        np.savez(out,tm=use&meas,rf2=rf2,N=N,sg=sg,h=h.astype(np.int16),E2=E2,AI=np.clip(e[li],0,50),sp=x[4].reshape(-1)[li],known=known,use=use,s2=A['s2'],eps=rec['eps'],W=W,ph=ph,cell=np.array([c.a,c.b,c.c,c.alpha,c.beta,c.gamma]),vol=c.volume,
          heavy=np.array([s.fract.tolist() for s in S if s.element.name not in('H','D')]),allp=np.array([s.fract.tolist() for s in S]))
    except Exception as ex: print(sid,repr(ex)[:150],flush=True)
if __name__=='__main__':
    from multiprocessing import Pool
    os.makedirs(CACHE,exist_ok=True); L=list(csv.DictReader(open(sys.argv[1]))); t=time.time()
    with Pool(int(sys.argv[4]) if len(sys.argv)>4 else 4) as p: list(p.imap_unordered(job,L,1))
    print('done',len(L),time.time()-t)

"""Charge flipping with different update rules for the unmeasured amplitudes (Section 2.9 of the paper).
usage: [CACHE=dir] python phasing.py LIST.csv OUT.json METHODS(; separated) [--angle 35] [--rep 0] [--trials 2] [--max n] [--workers 4]
method = name or name:param=..,param=..   Every trial is scored; all methods start from the same random phases.
The structures are read from the cache written by phasing_prep.py.  Methods of the paper:
  free                                conventional, no completion
  fix                                 conventional, missing amplitudes fixed at the network estimates
  free:sym=.5,pk=.8,w2=0              this procedure without completion
  soft:w=.5,sym=.5,pk=.8,w2=.5,s2=.4  this procedure with the network estimates (add ,src=sp for the sparse model)
  fix:src=full,sym=.5,pk=.8,w2=.5,s2=.4   this procedure with the true values"""
import os; os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,csv,json,time,argparse
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np,torch,gemmi,scipy.fft as sf
from grid_cf import put,best_cc
from eval_atoms import peaks,score
torch.set_num_threads(1); T=torch.from_numpy
def parse(m):
    n,_,p=m.partition(':'); return n,{k:(float(v) if v.replace('.','').replace('-','').isdigit() else v) for k,v in (q.split('=') for q in p.split(',') if q)}
def rule(n,p,a,E,c,it,st,Z):
    """new amplitude of the unmeasured reflections; a = |F_calc|, E = estimate, c = progress 0..1, st = state"""
    if n=='fix': return E
    if n=='soft': return p.get('w',.5)*E+(1-p.get('w',.5))*a
    if n=='far2calc': w=p.get('w',1)*torch.exp(-(a-E)**2/(2*p['s']**2)); return w*E+(1-w)*a          # large difference -> F_calc
    if n=='far2est': w=1-torch.exp(-(a-E)**2/(2*p['s']**2)); return w*E+(1-w)*a                       # large difference -> F_est
    if n=='clip': return torch.minimum(torch.maximum(a,(E-p['t']).clamp(min=0)),E+p['t'])
    if n=='anneal': w=max(0.,1-c/p.get('e',1))*p.get('w',1); return w*E+(1-w)*a
    if n=='mem':                                                                                     # the estimate itself is updated
        S=st.setdefault('E',E.clone()); d=a-S; g=p['g']*(torch.exp(-d**2/(2*p['s']**2)) if 's' in p else 1); S+=g*d; return S
    if n=='bayes':                                                                                   # inverse-variance average; error of F_calc from the measured reflections
        v=p.get('k',1)*st['c2']; S=Z['S'] if 's' not in p else p['s']; w=v/(v+S**2); return w*E+(1-w)*a
    if n=='late': w0=p.get('w',.5); w=w0 if c<p.get('c',.5) else w0*torch.exp(-(a-E)**2/(2*p['s']**2)); return w*E+(1-w)*a   # soft first, then by the difference
    if n=='softI': w=p.get('w',.5); return torch.sqrt(w*E**2+(1-w)*a**2)
    if n=='ramp': w=p['a']+(p['b']-p['a'])*c; return w*E+(1-w)*a
    if n=='sig': w=Z['S']; w=(1-(w/p['s'])**2).clamp(0,1); return w*E+(1-w)*a                          # weight from the expected error only
    raise ValueError(n)
import numba as nb
@nb.njit(cache=True,fastmath=True)
def _pk(r,n,k):
    """density kept only around the n highest peaks (n = number of non-H atoms in the cell, from the composition)"""
    G=r.shape[0]; f=r.ravel(); sd=f.std(); out=np.zeros_like(r); th=2*sd
    for _ in range(3):
        V=[r[0,0,0] for _ in range(0)]; P=[0 for _ in range(0)]
        for x in range(G):
            for y in range(G):
                for z in range(G):
                    v=r[x,y,z]
                    if v<=th: continue
                    ok=True
                    for a in range(-k,k+1):
                        for b in range(-k,k+1):
                            for c in range(-k,k+1):
                                if r[(x+a)%G,(y+b)%G,(z+c)%G]>v: ok=False; break
                            if not ok: break
                        if not ok: break
                    if ok: V.append(v); P.append((x*G+y)*G+z)
        if len(V)>=n: break
        th*=.5
    o=np.argsort(-np.array(V))[:n]
    for i in o:
        q=P[i]; x,y,z=q//(G*G),q//G%G,q%G
        for a in range(-k,k+1):
            for b in range(-k,k+1):
                for c in range(-k,k+1):
                    X,Y,W=(x+a)%G,(y+b)%G,(z+c)%G; v=r[X,Y,W]
                    if v>0: out[X,Y,W]=v
    return out
def atoms(rho,n,k=2): return T(_pk(rho.numpy(),n,k))
def centre(F,Z):
    G=Z['G']; c=torch.fft.irfftn(F*F,s=(G,)*3); t=np.unravel_index(int(c.argmax()),(G,)*3); g=torch.fft.fftfreq(G)*G; l=torch.arange(G//2+1.); x=(g[:,None,None]*t[0]+g[None,:,None]*t[1]+l[None,None]*t[2])*np.pi/G
    return torch.polar(torch.ones_like(x),x)
def flip(Z,n,p,F0,iters,kd=.3):
    A,O,Mi,Es,g3=Z['A'],Z['O'],Z['M'],Z['E'][p.get('src','AI')],(Z['G'],)*3; F=F0.clone(); st={}
    if n=='zero': n='free'
    f0=torch.zeros_like(O); f0[0,0,0]=True
    b=p.get('b',0); weak=None; iters=int(p.get('it',iters))
    if p.get('pi'):                                             # Oszlanyi & Suto 2005: weak measured reflections keep |F_calc|, phase + pi/2
        weak=O&(A<torch.quantile(A[O],p['pi'])); f0[0,0,0]=True
    if n=='none': iters=0
    if p.get('init')=='true': F=Z['Ft'].clone()
    elif n!='free' : F=F+torch.where(Mi,Es*F.new_tensor(1.)*Z['P0'],F*0)
    for it in range(iters):
        if 'sym' in p and Z['cen']:                              # centrosymmetric space group: find the centre once, then keep F real
            if it==int(p['sym']*iters): F=F*centre(F,Z)
            if it>=int(p['sym']*iters): F=F.real+0j
        rho=torch.fft.irfftn(F,s=g3); d=kd*rho.std(); pk=('pk' in p and it>=p['pk']*iters) or ('alt' in p and it%p['alt']>=p['alt']-p.get('na',20)); Fn=torch.fft.rfftn(atoms(rho,int(Z['n']*p.get('pn',1)+.5)) if pk else torch.where(rho<d,-rho,rho)); a=Fn.abs(); k=float((a[O]*A[O]).sum()/(a[O]**2).sum()) if pk else 1.; Fn=Fn*k; a=a*k; q=((1+b)*A-b*a).clamp(min=0)/a.clamp(min=1e-20) if it<iters-1 else A/a.clamp(min=1e-20)
        if weak is not None and it<iters-1: q=torch.where(weak,1j*Z['sgn'],q+0j)
        if n=='free': F=Fn*torch.where(O,q,(Mi|f0).float())
        else:
            if n=='bayes': st['c2']=float(((a[O]-A[O])**2).mean())
            if pk and 'w2' in p: w=p['w2']*(torch.exp(-(a-Es)**2/(2*p['s2']**2)) if 's2' in p else 1); t=w*Es+(1-w)*a   # atomic stage
            else: t=rule(n,p,a,Es,it/iters,it,st,Z)
            F=Fn*torch.where(O,q,torch.where(Mi,t/a.clamp(min=1e-20),f0.float()))
    return torch.fft.irfftn(F,s=g3).numpy(),*((float((a[O]-A[O]).abs().sum()/A[O].sum()),float((a[Mi]-Es[Mi]).abs().sum()/max(Es[Mi].sum(),1e-9))) if iters else (0.,0.))
def job(a):
    sid,seed,ang,rep,trials,iters,ms=a; f=os.path.join(os.environ.get('CACHE','cache'),f'{sid}_{ang:g}.npz')
    if not os.path.exists(f): return
    try:
        t0=time.time(); z=np.load(f); N=int(z['N']); G=4*N; h=z['h'].astype(int); use=z['use']; kn=z['known']&use; mi=use&~z['known']; E2=z['E2']
        if mi.sum()<5 or E2[mi].sum()<=0: return
        B=lambda m:T(put(m.astype(np.float32),h,G))>0; amp=np.sqrt(E2)
        Es={k:np.sqrt(np.clip(z[k],0,50))*mi for k in('AI','sp')}; Es['full']=amp*mi; Es['zero']=0*amp
        from scipy.spatial import cKDTree
        Bm=np.array(gemmi.UnitCell(*z['cell']).frac.mat.tolist()); hk=h[:,kn].T@Bm; ds=cKDTree(np.r_[hk,-hk]).query(h.T@Bm)[0]; e=Es['AI']; sg=(.408*(1-np.exp(-e/.562))+.121*ds+.237*abs(e-Es['sp'])+.042).clip(.05)
        ptrue=np.exp(1j*z['ph']); hs=np.ones_like(E2)
        Z=dict(sgn=T(put(1j*hs,h,G)).imag.float(),Fx=(amp*kn*ptrue,ptrue),S=T(put(sg,h,G)),G=G,A=T(put(amp*kn,h,G)),O=B(kn),M=B(mi),E={k:T(put(v,h,G)) for k,v in Es.items()})
        tm=z['tm'] if 'tm' in z else use; mt=mi&tm; ref=sf.irfftn(put((amp*tm*np.exp(1j*z['ph'])).astype(np.complex64),h,G),s=(G,)*3); cell=gemmi.UnitCell(*z['cell']); H,Al=(-z['heavy'])%1,(-z['allp'])%1
        Z['n']=len(H); Z['cen']=gemmi.find_spacegroup_by_number(int(z['sg'])).is_centrosymmetric(); r=dict(id=sid,sg=int(z['sg']),N=N,vol=float(z['vol']),miss=float((2*mi.sum())/(2*use.sum()-1)),ccAI=float(np.corrcoef(Es['AI'][mt],amp[mt])[0,1]),RI=float(abs(z['AI']-E2)[mt]@z['W'][mt]/(E2[mt]@z['W'][mt])),m={m:[] for m in ms}); rng=np.random.default_rng(seed+10**8*rep)
        for _ in range(trials):
            P=np.exp(1j*rng.uniform(-np.pi,np.pi,h.shape[1])*np.r_[0,np.ones(h.shape[1]-1)]).astype(np.complex64); F0=T(put((amp*kn*P).astype(np.complex64),h,G)); Z['P0']=T(put(P,h,G))
            for m in ms:
                n,p=parse(m); Z['Ft']=T(put((amp*kn*ptrue+Es[p.get('src','AI')]*ptrue*(p.get('src')!='zero' and n not in('free','zero'))).astype(np.complex64),h,G)) if p.get('init')=='true' else None; rho,R,Rm=flip(Z,n,p,F0,iters); cc,mm=best_cc(rho,ref); r['m'][m].append([R,score(cell,H,Al,peaks(mm,len(H)),.5)[0],cc,Rm])
        r['t']=time.time()-t0; return r
    except Exception as e: return dict(id=sid,err=repr(e)[:200])
def main():
    from multiprocessing import Pool
    ap=argparse.ArgumentParser(); ap.add_argument('list'); ap.add_argument('out'); ap.add_argument('methods'); ap.add_argument('--angle',type=float,default=35); ap.add_argument('--rep',type=int,default=0); ap.add_argument('--trials',type=int,default=2); ap.add_argument('--iters',type=int,default=600); ap.add_argument('--max',type=int,default=10**6); ap.add_argument('--workers',type=int,default=4); a=ap.parse_args()
    D=json.load(open(a.out)) if os.path.exists(a.out) else []; ids={r['id'] for r in D}; L=[r for r in csv.DictReader(open(a.list)) if os.path.exists(os.path.join(os.environ.get('CACHE','cache'),f"{r['cod_id']}_{a.angle:g}.npz"))][:a.max]
    J=[(r['cod_id'],int(r['seed']),a.angle,a.rep,a.trials,a.iters,a.methods.split(';')) for r in L if r['cod_id'] not in ids]; t=time.time()
    with Pool(a.workers) as p:
        for r in p.imap_unordered(job,J,1):
            if r is None: continue
            D.append(r); json.dump(D,open(a.out+'.tmp','w')); os.replace(a.out+'.tmp',a.out)
            if 'err' in r: print(r,flush=True)
    print('done',len(D),time.time()-t)
if __name__=='__main__': main()

"""Read-only checks for the five-source centroid diagnostic. Use --refit for grid replay."""
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
import os, sys, csv
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.linalg import sqrtm, solve
from scipy.special import expit

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'xpieceprefixtrust-v1'/'receipts'
SOURCES='wire reviews xsum arxiv c4'.split()
MODELS=('dot','radial')
TASKS=[(m,s) for s in range(46101,46110) for m in MODELS]
PAIRS='DH DR DE TH TE TB OH'.split()
ARMS='HDROTEB'

def check_files():
    def digest(p):
        return sha256(p.read_bytes()).hexdigest()
    lock=ROOT/'LOCK.sha256'
    assert digest(lock)=='dccaf1ccddf66e91101803cb5b182225372980d4a308065a162f165ad21770e5'
    assert digest(ROOT/'experiment.py')=='d8481e772585948c0d61a39020a0c55cc1aed4d73ef33f6c153eff12746fde36'
    for line in lock.read_text().splitlines():
        h,path=line.split()
        assert digest(ROOT/path)==h,path
    assert {p.name for p in (ROOT/'fits').glob('*.npz')}=={f'{m}-{s}-C.npz' for m,s in TASKS}

def close(a,b,tol=1e-8):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol,equal_nan=False)

def mixture(z,g):
    # Realized likelihood relative to A, explicitly in normalized log coordinates.
    return np.logaddexp(-np.logaddexp(0,z),g-np.logaddexp(0,-z))

def initial(g):
    # Independent bisection in log odds, derivative rescaled by p(1-p).
    lo,hi=-12.,12.
    for _ in range(64):
        z=(lo+hi)/2
        u=np.tanh(g/2)
        if np.mean(u/(1+np.tanh(z/2)*u))>0:lo=z
        else:hi=z
    return (lo+hi)/2

def check_fit(train,valid,y,t,w,setting):
    value,penalty,recorded=setting
    assert penalty in (0.,.001,.01,.1,1.) and 0<=recorded<1e-4 and abs(w[0])<=12
    z=w[0]+valid@w[1:]
    close(mixture(z,t).mean(),value)
    if not penalty:
        close(w[1:],0)
        close(w[0],initial(y),1e-6)
        return
    z=w[0]+train@w[1:]
    grad=(np.tanh(z/2)-np.tanh((z+y)/2))/2
    b=grad.mean()
    if w[0]==-12:b=min(b,0.)
    if w[0]==12:b=max(b,0.)
    maximum=max(abs(b),abs(train.T@grad/len(train)+penalty*w[1:]).max())
    close(maximum,recorded,1e-7)
    assert maximum<1e-4

def grid(train,valid,P,ws,settings):
    # Also replay the original optimizer, preserving its training arithmetic.
    from experiment import get,select
    x,g=get(np.vstack(train))
    v,y=get(np.vstack(valid))
    mu=x.mean(0)
    sd=x.std(0).clip(.01)
    x,v=[((z-mu)/sd).clip(-6,6) for z in (x,v)]
    m=x[:,2:].mean(0)
    def edit(d):
        r=d.copy()
        r[:,2:]-=(d[:,2:]-m)@P
        return r
    for i,(a,b) in enumerate(((x,v),(edit(x),edit(v)),(x[:,:2],v[:,:2]))):
        score,w,lam,grad=select(a,g,b,y)
        assert lam==settings[i,1]
        close(score,settings[i,0])
        close(w,ws[i],1e-6)
        assert grad<1e-4

def worker(arg):
    model,seed,refit=arg
    name=f'{model}-{seed}-C.npz'
    with np.load(DATA/name) as f:
        rows=[f[f'prefix{i}'] for i in range(5)]
    results=[]
    with np.load(ROOT/'fits'/name) as archive:
        for i,test in enumerate(rows):
            fields={k[1:]:archive[k] for k in archive.files if k.startswith(str(i))}
            assert all(np.isfinite(v).all() for v in fields.values())
            remaining=[d for j,d in enumerate(rows) if i!=j]
            train=[d[:-len(d)//4] for d in remaining]
            valid=[d[-len(d)//4:] for d in remaining]
            def raw(d):
                x=np.column_stack((np.log1p(d[:,0]),d[:,1:194]))
                gain=d[:,195]-d[:,1]
                close(gain,d[:,200:319].sum(axis=1))
                return x,gain
            x,g=raw(np.concatenate(train))
            v,y=raw(np.concatenate(valid))
            t,h=raw(test)
            mean=x.mean(axis=0)
            sd=np.maximum(.01,x.std(axis=0))
            x,v,t=(np.clip((d-mean)/sd,-6,6) for d in (x,v,t))
            m=x[:,2:].mean(axis=0)
            centered=x[:,2:]-m
            centers=np.stack([u.mean(axis=0) for u in np.split(centered,np.cumsum(list(map(len,train)))[:-1])])
            assert np.linalg.matrix_rank(centers,tol=1e-9)==3
            # Row-vector metric projection from a covariance solve. No whitening
            # matrix or singular vectors of the original projection are used.
            C=centered.T@centered/len(x)+np.eye(192)*.01
            B=solve(C,centers.T,assume_a='pos')
            P=B@np.linalg.pinv(centers@B,rcond=1e-10)@centers
            close(P,fields['P'])
            close(P@P,P)
            close(C@P,P.T@C)
            close(centers@P,centers)
            close(P.trace(),3)
            def remove(d):
                return np.column_stack((d[:,:2],m+(d[:,2:]-m)@(np.eye(192)-P)))
            xd,vd,td=map(remove,(x,v,t))
            close(remove(td),td)
            close(td[:,2:]+(t[:,2:]-m)@P,t[:,2:])
            close(np.stack([u.mean(0) for u in np.split(xd[:,2:],np.cumsum(list(map(len,train)))[:-1])])-m,0)
            w,r,e=[fields[k] for k in ('w','r','e')]
            assert (w.shape,r.shape,e.shape)==((195,),(195,),(3,))
            for j,(a,b,beta) in enumerate(((x,v,w),(xd,vd,r),(x[:,:2],v[:,:2],e))):
                check_fit(a,b,g,y,beta,fields['settings'][j])
            if refit:grid(train,valid,fields['P'],(w,r,e),fields['settings'])
            H=w[0]+t@w[1:]
            removed=(t[:,2:]-m)@(P@w[3:])
            D=H-removed
            close(D,w[0]+td@w[1:])
            O=w[0]+t[:,:2]@w[1:3]+(m+(t[:,2:]-m)@P)@w[3:]
            close(fields['H'],H)
            close(fields['delta'],removed)
            close(fields['remaining'],H-O)
            # Directly solve against the principal matrix square root and
            # project using Gaussian Gram matrices rather than QR draws.
            L=sqrtm(C)
            assert np.isrealobj(L)
            close(L@L,C)
            coord=solve(L,(t[:,2:]-m).T,assume_a='pos').T
            mat=np.random.default_rng([49065,seed,i]).standard_normal((64,192,3))
            Q=mat.swapaxes(-1,-2)
            coeff=(mat@np.linalg.inv(Q@mat)@(Q@(L@w[3:]))[...,None])[:,:,0]
            random=coord@coeff.T
            close((random**2).mean(),fields['random_ms'])
            R=mixture(H[:,None]-random,h[:,None]).mean(1)
            T=r[0]+td@r[1:]
            E=e[0]+t[:,:2]@e[1:]
            score=np.stack([mixture(z,h) if z is not None else R for z in (H,D,None,O,T,E,test[:,1])])
            close(score,fields['scores'])
            np.testing.assert_array_equal(fields['den'],test[:,196])
            for j,z in enumerate(np.split(v,np.cumsum(list(map(len,valid)))[:-1])):
                b=initial(raw(train[j])[1])
                signal=(np.tanh((b+raw(valid[j])[1])/2)-np.tanh(b/2))/2
                slope=(signal@(z[:,2:]-m))/len(signal)
                close(fields['slopes'][j],[b,slope@P@w[3:],slope@(np.eye(192)-P)@w[3:]],1e-7)
            # Use the checked original values for exact ties in signed starts.
            block=fields['scores']
            results.append((block,fields['den'].reshape(-1,32).sum(1)))
    return results

def decisions(data):
    rows=list(csv.DictReader((ROOT/'tests.csv').open()))
    lookup={(r['model'],r['source'],r['contrast']):r for r in rows}
    assert len(lookup)==len(rows)==70
    rng=np.random.default_rng(49066)
    sample=lambda n:rng.multinomial(n,[1/n]*n,180000)
    seeds=sample(9)
    outcomes={}
    for i,src in enumerate(SOURCES):
        nbytes=data[0][i][1]
        for d in data:np.testing.assert_array_equal(d[i][1],nbytes)
        blocks=sample(len(nbytes))
        denominator=(blocks@nbytes)*9*np.log(2)/1000
        for model in MODELS:
            gains=np.stack([d[i][0] for d,(m,_) in zip(data,TASKS) if m==model])
            for code in PAIRS:
                row=lookup[model,src,code]
                a,b=map(ARMS.index,code)
                delta=(gains[:,a]-gains[:,b]).reshape(9,-1,32).sum(axis=2)
                draws=np.einsum('ij,jk,ik->i',seeds,delta,blocks,optimize=True)/denominator
                tail=.025/70
                lo,hi=np.quantile(draws,[tail,1-tail])
                est=1000*delta.mean(axis=0).sum()/nbytes.sum()/np.log(2)
                close([float(row[k]) for k in ('estimate','lo','hi')],[est,lo,hi])
                wins=int((delta.sum(1)>0).sum())
                losses=int((delta.sum(1)<0).sum())
                assert (wins,losses)==(int(row['wins']),int(row['losses'])),row
                outcomes[model,src,code]=int(lo>0 and wins>=8)-int(hi<0 and losses>=8)
    print('Verified 70 paired interval estimates, denominators and signed starts.')
    for model in MODELS:
        for arm,comparators in [('D','HRE'),('T','HEB')]:
            worst=[min(outcomes[model,s,arm+c] for c in comparators) for s in SOURCES]
            print(model,arm,'common wins',worst.count(1),'sources with harm',worst.count(-1),'advance',worst.count(1)>=4 and min(worst)>=0)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    check_files()
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(worker,[(m,s,'--refit' in sys.argv) for m,s in TASKS]))
    print('Verified locked inputs, all 90 projections, collapse, restoration, 64 random controls per fold, selected gradients, validation scores, posterior gains and slopes.')
    if '--refit' in sys.argv:print('Replayed all model-selection grids and checked selected coefficients.')
    if '--fits-only' not in sys.argv:decisions(results)

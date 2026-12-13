"""Independent edgewise audit of head-order sensitivity."""
import ast
import csv
import os
from pathlib import Path
import sys
import numpy as np

if not __debug__: raise RuntimeError('Enable assertions')
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent/'xpieceheadordercross-v1'
ARCH=('dot','radial')
METRIC=('remote','cal','logrank')
TEST=('gap','alignment')
STEPS=(0,32,128,512,1024,1536,2048)
N=1024


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-13,rtol=0)


def inputs():
    cwd=Path.cwd()
    try:
        os.chdir(ROOT)
        sys.path.insert(0,str(ROOT))
        import replay
        assert Path(replay.__file__).resolve()==ROOT/'replay.py'
        r,c=replay.load()
    finally:
        os.chdir(cwd)
    assert r.shape==(12,2,2,2,7,2,3) and c.shape==(12,2,2,2,2,3,N,2)
    np.testing.assert_array_equal(r[:,:,:,0,:3],r[:,:,:,1,:3])
    np.testing.assert_array_equal(r[:,:,0,0,0],r[:,:,1,0,0])
    return r,c


def records(table,key,n):
    with (ROOT/(table+'.csv')).open() as f:
        data=list(csv.DictReader(f))
    rows={tuple(v[t] for t in key.split()):v for v in data}
    assert len(rows)==len(data)==n
    return rows


def edges(x):
    # Input s,a,p,q,l,h,metric,doc. Compare within fixed q and within fixed p.
    raw=np.stack([x[:,:,1,0]-x[:,:,0,0],x[:,:,1,1]-x[:,:,0,1],
                  x[:,:,0,1]-x[:,:,0,0],x[:,:,1,1]-x[:,:,1,0]])
    z=raw.transpose(1,2,3,5,0,4,6)
    return z-z.mean(-2,keepdims=True)


def estimates(r,c):
    all_attention=edges(r.transpose(0,1,2,3,5,6,4)[...,None])
    h=all_attention[:,:,:,2,0,:,0]
    final=all_attention[:,:,:,6]
    z=edges(c.swapaxes(-1,-2))
    avg=z.mean(-1)
    # Compute per-head U by sample variance subtraction.
    noise=z.var(axis=-1,ddof=1)/N
    plug=np.concatenate([final[... ,0][:,:,:,None],avg],3)
    raw=(plug**2).mean(-1)
    corrected=raw.copy()
    corrected[:,:,:,1:]-=noise.mean(-1)
    early=corrected[...,:2].mean(-1)
    late=corrected[...,2:].mean(-1)
    alignment=(h[...,None,:]*plug[...,:2,:].mean(-2)).sum(-1)
    est=np.stack([early-late,alignment,early,late,raw[...,:2].mean(-1),raw[...,2:].mean(-1)],-1)
    return z,h,noise,est


def draws(z,h,noise,est,n=50000,batch=192):
    gen=np.random.default_rng(52377)
    starts=gen.integers(12,size=(n,12),dtype=np.int64)
    # Keep all four matched edges in the original 3D coordinate system.
    mat=np.ascontiguousarray(np.concatenate([z,z*z],axis=-2).reshape(-1,N).T)
    out=np.empty((n,2,2,3,2))
    for j in range(0,n,batch):
        k=min(batch,n-j)
        docs=gen.integers(N,size=(k,N),dtype=np.int64)
        weights=np.stack([np.bincount(d,minlength=N) for d in docs])/N
        comp=(weights@mat).reshape(k,12,2,2,2,4,6)
        mean,sq=comp[...,:3],comp[...,3:]
        u=mean**2-(sq-mean**2)/(N-1)-noise
        gap=u[...,:2,:].mean((-1,-2))-u[...,2:,:].mean((-1,-2))
        align=(mean[...,:2,:].mean(-2)*h[...,None,:]).sum(-1)
        if j in (0,batch):
            # Explicit repeated rows including repeated report identities.
            d=z[...,docs[0]]
            u0=(d.sum(-1)**2-(d*d).sum(-1))/(N*(N-1))-noise
            close(u[0],u0)
            close((d[...,:2,:,:].mean((-3,-1))*h[...,None,:]).sum(-1),align[0])
        values=np.empty((k,12,2,2,3,2))
        values[...,0,:]=est[...,0,:2]
        values[...,1:,0]=gap
        values[...,1:,1]=align
        b=np.stack([np.bincount(s,minlength=12) for s in starts[j:j+k]])/12
        out[j:j+k]=np.einsum('is,isabct->iabct',b,values)
    return out


def audit():
    r,c=inputs()
    heads=records('heads','arch layer start prefix suffix head',576)
    for s,a,p,q,l,h in np.ndindex(12,2,2,2,2,3):
        row=heads[ARCH[a],str(l+1),str(s),str(p),str(q),str(h)]
        close([float(row['remote_'+str(t)]) for t in STEPS],r[s,a,p,q,:,l,h])
        close([float(row[j]) for j in METRIC[1:]],c[s,a,p,q,l,h].mean(0))
    z,h,noise,est=estimates(r,c)
    starts=records('starts','arch layer metric start',144)
    summaries=records('tests','arch layer metric test',24)
    saved=np.empty_like(est)
    table=np.empty((2,2,3,2,3))
    for a,l,m in np.ndindex(2,2,3):
        key=ARCH[a],str(l+1),METRIC[m]
        for s in range(12):
            row=starts[key+(str(s),)]
            saved[s,a,l,m]=[float(row[k]) for k in ('gap','alignment','early','late','early_plugin','late_plugin')]
        for t in range(2):
            r0=summaries[key+(TEST[t],)]
            vals=est[:,a,l,m,t]
            assert int(r0['positive'])==(vals>0).sum()
            assert int(r0['negative'])==(vals<0).sum()
            table[a,l,m,t]=[float(r0[k]) for k in ('estimate','lo','hi')]
    close(saved,est)
    print('Checked 576 heads, 144 bundle rows, 24 sign counts. Max bundle error',abs(saved-est).max())
    y=draws(z,h,noise,est)
    sorted_draws=np.sort(y,axis=0)
    p=(len(y)-1)/960
    i=int(p)
    lo,hi=[(1-(p-i))*v[i]+(p-i)*v[i+1] for v in (sorted_draws,sorted_draws[::-1])]
    mean=est[...,:2].mean(0)
    result=np.stack([mean,lo,hi],-1)
    close(result,table)
    print('50,000 paired Cartesian draws, max estimate error',abs(result[...,0]-table[...,0]).max(),
          'max interval endpoint error',abs(result[...,1:]-table[...,1:]).max())
    lines=(ROOT/'decision.log').read_text().splitlines()
    assert len(lines)==29
    flag=((mean>0)&(lo>0)).astype(int)-((mean<0)&(hi<0)).astype(int)
    for a,l,m,t in np.ndindex(2,2,3,2):
        assert f'{ARCH[a]} {l+1} {METRIC[m]} {TEST[t]} {flag[a,l,m,t]}' in lines
        if l==1:
            v=est[:,a,l,m,t]
            print(ARCH[a],METRIC[m],TEST[t],f'{v.mean():+.10g} [{lo[a,l,m,t]:+.10g}, {hi[a,l,m,t]:+.10g}]',
                  'positive',int((v>0).sum()),'of 12, nonpositive draws',int((y[:,a,l,m,t]<=0).sum()),
                  'smallest leave-one-bundle-out mean',float((v.sum()-v.max())/11))
    claims={}
    for a,name in enumerate(ARCH):
        claims[name]={TEST[t]:bool((flag[a,1,:2,t]==1).all()) for t in range(2)}
    claims['both']={k:all(claims[a][k] for a in ARCH) for k in TEST}
    for name,values in claims.items():
        assert [ast.literal_eval(line.split(' ',1)[1]) for line in lines if line.startswith(name+' {')]==[values]
    assert 'Primary early order sensitivity '+str(claims['both']['gap']) in lines
    assert 'Secondary step-128 alignment '+str(claims['both']['alignment']) in lines
    print('All decisions verified',claims)
    for a,name in enumerate(ARCH):
        for m in (0,1):
            gap=est[:,a,1,m,0]
            print(name,METRIC[m],'largest bundle share',gap.max()/gap.sum(),
                  'plug-in gap',np.mean(est[:,a,1,m,4]-est[:,a,1,m,5]))
if __name__=='__main__':audit()

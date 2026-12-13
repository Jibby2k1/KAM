"""Factorial contrasts of physical head roles. See STATS.md."""
import csv
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Enable assertions')
ARCH=('dot','radial')
METRICS=('remote','cal','logrank')
TESTS=('gap','alignment')
STEPS=(0,32,128,512,1024,1536,2048)
DRAWS=50000
SEED=52377
TAIL=.025/24


def validate(remote,cost):
    assert remote.shape==(12,2,2,2,7,2,3)
    assert cost.shape==(12,2,2,2,2,3,1024,2)
    assert np.isfinite(remote).all() and np.isfinite(cost).all()
    assert remote.min()>=-1e-6 and remote.max()<=1+1e-6
    # All four fits share initialization. The suffix cannot affect step 128.
    for t in (0,1,2):
        np.testing.assert_array_equal(remote[:,:,:,0,t],remote[:,:,:,1,t])
    np.testing.assert_array_equal(remote[:,:,0,0,0],remote[:,:,1,0,0])


def center(x):
    return x-x.mean(axis=-2,keepdims=True)


def estimands(remote,cost):
    validate(remote,cost)
    # [start,arch,layer,metric,prefix,suffix,head,document]
    a=center(remote.astype(float).transpose(0,1,5,4,2,3,6)[...,None])
    h=a[:,:,:,2,1,0,:,0]-a[:,:,:,2,0,0,:,0]
    c=center(cost.astype(float).transpose(0,1,4,7,2,3,5,6))
    def effects(x):
        n=x.shape[-1]
        def energy(v):
            # two matched edges, averaged over opposite factor and heads
            naive=(v.mean(-1)**2).mean((-1,-2))
            if n==1:
                return naive,naive
            u=(n*naive-(v*v).mean((-3,-2,-1)))/(n-1)
            return u,naive
        p=x[...,1,:,:,:]-x[...,0,:,:,:]
        q=x[...,1,:,:]-x[...,0,:,:]
        ep,vp=energy(p)
        eq,vq=energy(q)
        align=(p.mean((-3,-1))*h[:,:,:,None,:]).sum(-1)
        return np.stack([ep-eq,align,ep,eq,vp,vq],-1)
    return np.concatenate([effects(a[:,:,:,6:]),effects(c)],3),c,h


def resample(est,c,h,n=DRAWS,chunk=256):
    """Bootstrap with one draw of starts and reports common to all contrasts."""
    assert n>0 and chunk>0
    rng=np.random.Generator(np.random.PCG64(SEED))
    starts=rng.integers(12,size=(n,12),dtype=np.int64)
    nd=c.shape[-1]
    # Polarization cancels the shared squared interaction. Use an orthonormal
    # basis for centered three-head vectors to shrink the contraction.
    basis=np.array([[1,-1,0],[1,1,-2]])/np.sqrt([[2],[6]])
    v=c[...,1,0,:,:]-c[...,0,1,:,:]
    w=c[...,1,1,:,:]-c[...,0,0,:,:]
    def project(x):
        return np.einsum('...hd,kh->...kd',x,basis)
    z=np.concatenate([project(v),project(w),(v*w).sum(-2,keepdims=True)],-2)
    mat=np.ascontiguousarray(z.reshape(-1,nd).T)
    direction=(h@basis.T)[...,None,:]
    correction=est[...,1:,0]-(est[...,1:,4]-est[...,1:,5])
    out=np.empty((n,2,2,3,2))
    for j in range(0,n,chunk):
        k=min(chunk,n-j)
        ids=rng.integers(nd,size=(k,nd),dtype=np.int64)
        ids+=np.arange(k)[:,None]*nd
        mult=np.bincount(ids.ravel(),minlength=k*nd).reshape(k,nd)
        sums=(mult.astype(float)@mat).reshape(k,12,2,2,2,5)
        left,right=sums[...,:2],sums[...,2:4]
        gap=((left*right).sum(-1)-sums[...,4])/(3*nd*(nd-1))
        align=((left+right)*direction).sum(-1)/(2*nd)
        sampled=np.empty((k,12,2,2,3,2))
        sampled[...,0,:]=est[...,0,:2]
        sampled[...,1:,0]=gap+correction
        sampled[...,1:,1]=align
        out[j:j+k]=sampled[np.arange(k)[:,None],starts[j:j+k]].mean(1)
    return out


def tables(remote,cost,n=DRAWS):
    est,c,h=estimands(remote,cost)
    lo,hi=np.quantile(resample(est,c,h,n),[TAIL,1-TAIL],axis=0,method='linear')
    tests,starts,heads=[],[],[]
    for a,l,m in np.ndindex(2,2,3):
        key=dict(arch=ARCH[a],layer=l+1,metric=METRICS[m])
        for s,v in enumerate(est[:,a,l,m]):
            starts.append(dict(**key,start=s,gap=v[0],alignment=v[1],early=v[2],late=v[3],
                               early_plugin=v[4],late_plugin=v[5]))
        for t,name in enumerate(TESTS):
            vals=est[:,a,l,m,t]
            tests.append(dict(**key,test=name,estimate=vals.mean(),lo=lo[a,l,m,t],hi=hi[a,l,m,t],
                              positive=int((vals>0).sum()),negative=int((vals<0).sum())))
    avg=cost.mean(-2)
    for s,a,p,q,l,i in np.ndindex(12,2,2,2,2,3):
        row=dict(arch=ARCH[a],layer=l+1,start=s,prefix=p,suffix=q,head=i,
                 cal=avg[s,a,p,q,l,i,0],logrank=avg[s,a,p,q,l,i,1])
        row.update({f'remote_{step}':remote[s,a,p,q,t,l,i] for t,step in enumerate(STEPS)})
        heads.append(row)
    return dict(tests=tests,starts=starts,heads=heads)


def self_test():
    rng=np.random.default_rng(101)
    r=rng.uniform(.1,.9,(12,2,2,2,7,2,3))
    r[:,:,:,1,:3]=r[:,:,:,0,:3]
    r[:,:,1,:,0]=r[:,:,0,:,0]
    y=rng.normal(size=(12,2,2,2,2,3,1024,2))
    est,c,h=estimands(r,y)
    # Literal matched edges. Off-diagonal estimate via summed products.
    def literal(z):
        z=z-z.mean(-2,keepdims=True)
        d=z.shape[-1]
        def u(v):
            return ((v.sum(-1)**2-(v**2).sum(-1))/(d*(d-1))).mean(-1)
        e=sum(u(z[...,1,t,:,:]-z[...,0,t,:,:]) for t in (0,1))/2
        l=sum(u(z[...,t,1,:,:]-z[...,t,0,:,:]) for t in (0,1))/2
        align=((z[...,1,:,:,:]-z[...,0,:,:,:]).mean((-3,-1))*h[...,None,:]).sum(-1)
        return np.stack([e-l,align],-1)
    np.testing.assert_allclose(literal(c),est[...,1:,:2],atol=1e-12)
    n=7
    g=np.random.default_rng(SEED)
    starts=g.integers(12,size=(n,12))
    docs=g.integers(1024,size=(n,1024))
    expected=[]
    for s,d in zip(starts,docs):
        v=est[...,:2].copy()
        v[...,1:,:]=literal(c[...,d])
        v[...,1:,0]+=est[...,1:,0]-est[...,1:,4]+est[...,1:,5]
        expected.append(v[s].mean(0))
    for chunk in [1,4,7]:
        np.testing.assert_allclose(resample(est,c,h,n,chunk),expected,atol=1e-12,rtol=0)
    # Exact early-only trajectory, late-only trajectory and pure interaction.
    base=np.full_like(r,.5)
    effects=np.zeros_like(y)
    v=np.array([.125,-.125,0])
    for p,q in np.ndindex(2,2):
        base[:,:,p,q,2]+=p*v
        base[:,:,p,q,6,0]+=q*v
        base[:,:,p,q,6,1]+=p*v
        effects[:,:,p,q,0]+=(p^q)*v[:,None,None]
        effects[:,:,p,q,1]+=p*v[:,None,None]
    e,_,_=estimands(base,effects)
    np.testing.assert_allclose(e[:,:,0,0,0],-1/96)
    np.testing.assert_allclose(e[:,:,0,1:,:2],0,atol=1e-14)
    np.testing.assert_allclose(e[:,:,1,:,0],1/96)
    np.testing.assert_allclose(e[:,:,1,:,1],1/32)
    print('Exact matched edges, interaction cancellation, alignment, bootstrap and chunk invariance passed.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test or no arguments.')
    else:
        from replay import load
        for name,rows in tables(*load()).items():
            with open(name+'.csv','w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)

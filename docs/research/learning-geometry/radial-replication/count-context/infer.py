"""Count-context ablations. See STATS.md for scope and orientation."""
import csv
import io
import hashlib
from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS=('dot','radial')
PANELS=('rfc','cordis')
DEPLOY=('neural','blend')
RULES=('ordinary','full','unigram','shuffled')
PAIRS=((0,1),(2,1),(3,1),(0,2),(0,3))
METRICS=('cal','logrank','accuracy','mrr')
DRAWS=50000
RNG_SEED=55377
TAIL=.025/120

NCALL = 166
GROUP_SHA = 'b467a6cefa6ae752823f261acbf7e99d97a9ee0393dcef7e4746273c366338fe'


def _groups():
    path = Path(__file__).resolve().parent.parent/'gate-rank/group.npy'
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==GROUP_SHA
    g = np.load(io.BytesIO(b),allow_pickle=False)
    assert g.shape==(1024,) and g.dtype.kind in 'iu'
    assert np.array_equal(np.unique(g),np.arange(NCALL))
    assert np.array_equal(g[::2],g[1::2])
    assert np.max(np.bincount(g))<=20
    return g


def _aggregate(delta,panel):
    """Return per-call sums over original works and call sizes in works."""
    x = np.asarray(delta,dtype=np.float64)
    assert x.shape == (60,6,4,1024) and np.isfinite(x).all()
    assert panel in PANELS
    group = _groups() if panel=='cordis' else np.arange(1024)
    keys = group
    order = np.argsort(keys,kind='stable')
    starts = np.r_[0,np.cumsum(np.bincount(keys))[:-1]]
    sums = np.add.reduceat(np.take(x,order,axis=-1),starts,axis=-1)
    return sums,np.bincount(group)


def resample(delta,panel,n=DRAWS,chunk=512):
    """Return n by tests paired draws. Recreate exactly the same stream per family."""
    assert n>0 and chunk>0
    sums,sizes = _aggregate(delta,panel)
    width=len(sizes)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weight(rows,width):
        ix = rng.integers(width,size=(rows,width),dtype=np.int64)
        ix += width*np.arange(rows)[:,None]
        return np.bincount(ix.ravel(),minlength=rows*width).reshape(rows,width)

    tests = len(sums)
    s = weight(n,6)
    o = weight(n,4)
    pairs = (s[:,:,None]*o[:,None,:]).reshape(n,24)
    mat = np.ascontiguousarray(sums.reshape(tests*24,width))
    result = np.empty((n,tests))
    for i in range(0,n,chunk):
        k = min(n-i,chunk)
        calls = weight(k,width)
        denom = (calls@sizes)*24
        v = (calls.astype(float)@mat.T).reshape(k,tests,24)
        result[i:i+k] = np.einsum('ktc,kc->kt',v,pairs[i:i+k])/denom[:,None]
    return result


def tables(data,n=DRAWS):
    assert set(data)==set(PANELS)
    tests,cells,scores,margins,paired=[],[],[],[],[]
    for panel,x in data.items():
        assert x.shape==(6,4,2,2,4,1024,4) and np.isfinite(x).all()
        np.testing.assert_allclose(x[...,2]*150,np.rint(x[...,2]*150),atol=1e-10,rtol=0)
        delta={}
        for a,d in np.ndindex(2,2):
            y=x[:,:,a,d]
            for j,name in enumerate(RULES):
                base=dict(panel=panel,arch=ARCHS[a],deployment=DEPLOY[d],rule=name)
                def metrics(vals):
                    return dict(zip(METRICS,vals),ppl=np.exp(vals[0]))
                m=y[:,:,j].mean(-2)
                scores.append(dict(**base,**metrics(m.mean((0,1)))))
                for s,o in np.ndindex(6,4):
                    cells.append(dict(**base,seed=50411+s,order=o,**metrics(m[s,o])))
            for left,right in PAIRS:
                label=f'{ARCHS[a]}-{DEPLOY[d]}-{RULES[left]}-{RULES[right]}'
                for i,key in enumerate(METRICS[:3]):
                    z=y[:,:,left,:,i]-y[:,:,right,:,i]
                    delta[label,key]=-np.rint(z*150) if i==2 else z
        u=np.stack(list(delta.values()))
        lo,hi=np.quantile(resample(u,panel,n),[TAIL,1-TAIL],axis=0)
        for i,(label,m) in enumerate(delta):
            base=dict(panel=panel,contrast=label,metric=m)
            v=u[i].sum(-1)
            scale=150 if m=='accuracy' else 1
            tests.append(dict(**base,estimate=v.mean()/(1024*scale),lo=lo[i]/scale,hi=hi[i]/scale))
            for axis,w in [('start',v.mean(1)),('order',v.mean(0))]:
                for j,b in enumerate(w):
                    margins.append(dict(**base,axis=axis,index=j,estimate=b/(1024*scale)))
            for s,o in np.ndindex(6,4):
                paired.append(dict(**base,seed=50411+s,order=o,estimate=v[s,o]/(1024*scale)))
    return dict(scores=scores,cells=cells,tests=tests,margins=margins,contrasts=paired)


def fixture():
    y=np.zeros((6,4,2,2,4,1024,4))
    y[:]=[5,3,.2,.4]
    for i,k in enumerate([5,1,4,3]):
        y[:,:,:,:,i]+=[k/1024,k/2048,-k/150,0]
    t=tables(dict(rfc=y,cordis=y),11)
    assert len(t['tests'])==120
    for r in t['tests']:
        label=r['contrast'].split('-',2)[2]
        expected={'ordinary-full':4,'unigram-full':3,'shuffled-full':2,'ordinary-unigram':1,'ordinary-shuffled':2}[label]
        v=expected/dict(cal=1024,logrank=2048,accuracy=150)[r['metric']]
        np.testing.assert_allclose([r['estimate'],r['lo'],r['hi']],v,rtol=0,atol=1e-12)
    for p in PANELS:
        g=_groups() if p=='cordis' else np.arange(1024)
        rng=np.random.default_rng(RNG_SEED)
        idx=[rng.integers(k,size=(9,k)) for k in (6,4,len(set(g)))]
        z=np.random.default_rng(25).normal(size=(60,6,4,1024))
        groups=[np.flatnonzero(g==i) for i in range(len(set(g)))]
        ref=[]
        for s,o,c in zip(*idx):
            doc=np.concatenate([groups[j] for j in c])
            ref.append(z[:,s[:,None,None],o[None,:,None],doc].mean((1,2,3)))
        np.testing.assert_allclose(resample(z,p,9,4),ref,rtol=0,atol=1e-12)
    print('Verified 120 directions, exact accuracy scaling and literal repeated-call resampling.')
    return t

if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:fixture()
    else:
        raise SystemExit('Use --self-test or import tables(data) with paired per-document inputs.')

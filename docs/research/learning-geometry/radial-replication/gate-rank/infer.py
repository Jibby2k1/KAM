"""Observed-target rank and loss decomposition. See STATS.md for scope and orientation."""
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
CONTROLS=('scalar','sham')
METRICS=('nll','logrank','concentration','tail','flip_rate','flip_nll','worse_nll','tie_nll','improved_nll')
DRAWS=50000
RNG_SEED=52177
TAIL=.025/72


def validate(x):
    assert x.shape==(6,4,2,2,1024,9) and x.dtype==np.float64 and np.isfinite(x).all()
    np.testing.assert_allclose(x[...,0],x[...,1:4].sum(-1),atol=1e-10,rtol=0)
    np.testing.assert_allclose(x[...,0],x[...,5:].sum(-1),atol=1e-10,rtol=0)
    assert np.all((x[...,4]>=0)&(x[...,4]<=1))
    np.testing.assert_allclose(x[...,4]*150,np.rint(x[...,4]*150),rtol=0,atol=1e-10)
    assert np.all(x[...,5]>=0) and np.all(x[...,8]<=0)
    assert np.all(x[...,5][x[...,4]==0]==0)


NCALL = 166
GROUP_SHA = 'b467a6cefa6ae752823f261acbf7e99d97a9ee0393dcef7e4746273c366338fe'


def _groups():
    path = Path(__file__).resolve().parent/'group.npy'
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
    assert x.shape == (36,6,4,1024) and np.isfinite(x).all()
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
    tests,cells,events=[],[],[]
    for panel in PANELS:
        x=data[panel]
        validate(x)
        delta=x.transpose(2,3,5,0,1,4).reshape(36,6,4,1024)
        lo,hi=np.quantile(resample(delta,panel,n),[TAIL,1-TAIL],axis=0,method='linear')
        scores=x.mean(-2)
        for a,c in np.ndindex(2,2):
            key=dict(panel=panel,arch=ARCHS[a],contrast=CONTROLS[c])
            vals=scores[:,:,a,c]
            for s,o in np.ndindex(6,4):
                cells.append(dict(**key,start=s,seed=50411+s,order=o,**dict(zip(METRICS,vals[s,o]))))
            v=vals.mean((0,1))
            events.append(dict(**key,nll=v[0],**dict(zip(METRICS[4:],v[4:])),
                               flip_conditional_nll='' if v[4]==0 else v[5]/v[4],
                               identity_error=v[0]-sum(v[5:])))
            for m,name in enumerate(METRICS):
                j=18*a+9*c+m
                starts=vals[...,m].mean(1)
                orders=vals[...,m].mean(0)
                tests.append(dict(**key,metric=name,estimate=v[m],lo=lo[j],hi=hi[j],
                                  positive_starts=int((starts>0).sum()),negative_starts=int((starts<0).sum()),
                                  positive_orders=int((orders>0).sum()),negative_orders=int((orders<0).sum())))
    return dict(tests=tests,cells=cells,events=events)


def self_test():
    data={}
    for i,p in enumerate(PANELS):
        y=np.empty((6,4,2,2,1024,9))
        for a,c in np.ndindex(2,2):
            k=(4*i+2*a+c+1)/1024
            y[:,:,a,c]=[3*k,-k,2*k,2*k,.1,4*k,k,-k,-k]
        data[p]=y
    out=tables(data,13)
    assert {k:len(v) for k,v in out.items()}==dict(tests=72,cells=192,events=8)
    for row in out['tests']:
        v=data[row['panel']][0,0,ARCHS.index(row['arch']),CONTROLS.index(row['contrast']),0,METRICS.index(row['metric'])]
        np.testing.assert_allclose([row['estimate'],row['lo'],row['hi']],v,rtol=0,atol=1e-13)
    for row in out['events']:
        assert abs(row['identity_error'])<1e-13
        assert abs(row['flip_conditional_nll']-row['flip_nll']*10)<1e-12
    empty=tables({k:np.zeros_like(v) for k,v in data.items()},5)
    assert all(r['flip_conditional_nll']=='' for r in empty['events'])
    for idx in (0,2,4,6):
        corrupt=data['rfc'].copy()
        corrupt[0,0,0,0,0,idx]+=.001
        try:validate(corrupt)
        except AssertionError:continue
        raise AssertionError('Missed metric corruption')
    d=np.random.default_rng(22).normal(size=(36,6,4,1024))
    n=11
    for panel in PANELS:
        g=_groups() if panel=='cordis' else np.arange(1024)
        docs=[np.flatnonzero(g==j) for j in range(len(np.unique(g)))]
        gen=np.random.default_rng(RNG_SEED)
        s,o,c=[gen.integers(k,size=(n,k)) for k in [6,4,len(docs)]]
        explicit=[]
        for u,v,w in zip(s,o,c):
            selected=np.concatenate([docs[j] for j in w])
            explicit.append(d[:,u[:,None,None],v[None,:,None],selected].mean((1,2,3)))
        for chunk in (1,7,11):
            np.testing.assert_allclose(resample(d,panel,n,chunk),explicit,rtol=0,atol=1e-12)
    print('Verified 72 metric directions, decomposition checks, empty event handling and literal paired draws for both panels.')


if __name__=='__main__':
    if sys.argv[1:]==['--self-test']:
        self_test()
    else:
        raise SystemExit('Use --self-test or import tables(data) with paired per-document inputs.')

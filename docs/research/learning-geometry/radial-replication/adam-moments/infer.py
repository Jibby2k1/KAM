"""Factorial switch comparisons. See STATS.md for scope and orientation."""
import csv
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot', 'radial')
VARIANTS = tuple(''.join('OD'[v] for v in ix) for ix in np.ndindex(2,2,2,2))
METRICS = ('cal', 'logrank', 'accuracy', 'mrr')
DRAWS = 50000
RNG_SEED = 51177
TAIL = .025 / 144


def validate(x):
    assert x.shape == (6,4,2,2,2,2,2,x.shape[-2],4) and x.shape[-2] > 0
    assert x.dtype == np.float64 and np.isfinite(x).all()
    cal, lr, acc, mrr = np.moveaxis(x,-1,0)
    assert np.all((lr >= 0) & (lr <= cal + 1e-10) & (lr <= np.log(2046)+1e-10))
    assert np.all((acc >= 0) & (acc <= mrr+1e-10) & (mrr <= 1))


def split(main):
    """Within each parameter source, decompose the continuation interaction."""
    validate(main)
    d=main[:,:,:,:,:,:,1]-main[:,:,:,:,:,:,0]
    d00,d01,d10,d11=(d[:,:,:,:,m,v] for m,v in np.ndindex(2,2))
    m0,m1=d10-d00,d11-d01
    v0,v1=d01-d00,d11-d10
    m,v=(m0+m1)/2,(v0+v1)/2
    joint=d11-d00
    diff=d10-d01
    inter=d11-d10-d01+d00
    # Compute the fixed-continuation m by v interaction by a second route.
    k=main[:,:,:,:,1,1]-main[:,:,:,:,0,1]-main[:,:,:,:,1,0]+main[:,:,:,:,0,0]
    for x,y in [(joint,m+v),(joint,m0+v1),(joint,m1+v0),(diff,m-v),
                (inter,m1-m0),(inter,v1-v0),(inter,k[:,:,:,:,1]-k[:,:,:,:,0])]:
        np.testing.assert_allclose(x,y,atol=1e-12,rtol=0)
    return dict(M=m,V=v,A=joint,MminusV=diff,MV=inter),dict(M0=m0,M1=m1,V0=v0,V1=v1),d


def contrasts(main):
    effects,conditional,_=split(main)
    delta={}
    def add(label,x):
        for i,a in enumerate(ARCHS):
            for j,m in enumerate(METRICS[:3]):
                delta[a+'-'+label,m]=x[:,:,i,:,j]*(-1 if j==2 else 1)
    for name,x in effects.items():
        ordinary,direct=x[:,:,:,0],x[:,:,:,1]
        add('p0-'+name,ordinary)
        add('p1-'+name,direct)
        add('pooled-'+name,(ordinary+direct)/2)
        add('change-'+name,direct-ordinary)
    for name,x in conditional.items():
        add('pooled-'+name,x.mean(3))
    assert len(delta)==144
    return list(delta),np.stack(list(delta.values()))


def scores(x):
    return dict(zip(METRICS, x), ppl=np.exp(x[0]))


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x document array."""
    docs = delta.shape[-1]
    assert delta.shape == (144, 6, 4, docs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(144*24, docs))
    draws = np.empty((n, 144))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, docs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 144, 24)
        draws[j:j+k] = np.einsum('btc,bc->bt', v, cell[j:j+k])/(24*docs)
    return draws


def identity(s, o):
    return dict(start=s, seed=50411+s, order=o)


def tables(main, n=DRAWS):
    keys, delta = contrasts(main)
    lo, hi = np.quantile(resample(delta, n), [TAIL, 1-TAIL], axis=0, method='linear')
    tests, paired, margins = [], [], []
    for j, (label, metric) in enumerate(keys):
        key = dict(contrast=label, metric=metric)
        x = delta[j].mean(-1)
        counts = {}
        for name, vals in [('start', x.mean(1)), ('order', x.mean(0)), ('cell', x.ravel())]:
            counts['positive_'+name+'s'] = int((vals > 0).sum())
            counts['negative_'+name+'s'] = int((vals < 0).sum())
            if name != 'cell':
                for i, val in enumerate(vals):
                    margins.append(dict(**key, axis=name, index=i, estimate=val))
        tests.append(dict(**key, estimate=x.mean(), lo=lo[j], hi=hi[j], **counts))
        for s, o in np.ndindex(6, 4):
            paired.append(dict(**key, **identity(s, o), estimate=x[s, o]))
    means, cells = [], []
    m = main.mean(-2).reshape(6,4,2,16,4)
    for j, k in np.ndindex(2, 16):
        key = dict(arch=ARCHS[j], variant=VARIANTS[k])
        values = m[:, :, j, k]
        means.append(dict(**key, **scores(values.mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(**key, **identity(s, o), **scores(values[s, o])))
    _,cond,d=split(main)
    descriptions=[]
    for i,p in np.ndindex(2,2):
        terms={name:v[:,:,i,p] for name,v in cond.items()}
        terms.update({f'D{m}{v}':d[:,:,i,p,m,v] for m,v in np.ndindex(2,2)})
        for name,x in terms.items():
            y=x.mean((0,1,2))
            descriptions.append(dict(arch=ARCHS[i],p=p,effect=name,cal=y[0],logrank=y[1],accuracy_cost=-y[2]))
    return dict(tests=tests,scores=means,cells=cells,contrasts=paired,margins=margins,
                conditional=descriptions)


def self_test():
    x=np.empty((6,4,2,2,2,2,2,11,4))
    x[:]=[5.,2.,.3,.5]
    # Dpmv = 2 + 3p + (7+4p)m + (3-2p)v + (4-6p)mv.
    for i,p,m,v,c in np.ndindex(2,2,2,2,2):
        d=2+3*p+(7+4*p)*m+(3-2*p)*v+(4-6*p)*m*v
        x[:,:,i,p,m,v,c]+=(1+i)/1024*(p-m+v+c*d)*np.array([1,.5,-.25,0])
    expected={'p0':dict(M=9,V=5,A=14,MminusV=4,MV=4),
              'p1':dict(M=10,V=0,A=10,MminusV=10,MV=-2),
              'change':dict(M=1,V=-5,A=-4,MminusV=6,MV=-6),
              'pooled':dict(M=9.5,V=2.5,A=12,MminusV=7,MV=1,M0=9,M1=10,V0=2,V1=3)}
    out=tables(x,13)
    assert {k:len(v) for k,v in out.items()}==dict(tests=144,scores=32,cells=768,
                                                   contrasts=3456,margins=1440,conditional=32)
    for r in out['tests']:
        arch,stratum,e=r['contrast'].split('-')
        v=expected[stratum][e]*(1+ARCHS.index(arch))/1024*[1,.5,.25][METRICS.index(r['metric'])]
        assert r['lo']==r['estimate']==r['hi']==v
    # Exchanging m and v must reverse only the unambiguous direction contrast.
    a,_,_=split(x)
    b,_,_=split(x.swapaxes(4,5))
    for name,new,sign in [('M','V',1),('V','M',1),('A','A',1),('MminusV','MminusV',-1),('MV','MV',1)]:
        np.testing.assert_array_equal(a[name],sign*b[new])
    n=29
    z=np.random.default_rng(566).normal(size=(144,6,4,11))
    g=np.random.default_rng(RNG_SEED)
    ix=[g.integers(k,size=(n,k)) for k in (6,4,11)]
    direct=[z.take(s,1).take(o,2).take(d,3).mean((1,2,3)) for s,o,d in zip(*ix)]
    for chunk in [1,9,n]:
        np.testing.assert_allclose(resample(z,n,chunk),direct,rtol=0,atol=1e-12)
    print('Passed 144 directions, conditional and pooled identities, moment exchange and direct Cartesian draws.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        from replay import load
        main = load()
        assert main.shape==(6,4,2,2,2,2,2,1024,4)
        for name, rows in tables(main).items():
            with open(name+'.csv','w',newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

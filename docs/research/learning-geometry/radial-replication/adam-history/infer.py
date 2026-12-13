"""Ordinary continuation with donor Adam histories. See STATS.md for scope and orientation."""
import csv
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot', 'radial')
VARIANTS = ('ordinary','direct','displaced')
STEPS = (128,512,1024,2048,4096)
METRICS = ('cal', 'logrank', 'accuracy', 'mrr')
DRAWS = 50000
RNG_SEED = 54977
TAIL = .025 / 90


def validate(x):
    n=x.shape[-2]
    assert x.shape==(6,4,2,3,5,n,4) and n>0
    assert x.dtype==np.float64 and np.isfinite(x).all()
    cal,lr,acc,mrr=np.moveaxis(x,-1,0)
    assert np.all((lr>=0)&(lr<=cal+1e-10)&(lr<=np.log(2046)+1e-10))
    assert np.all((acc>=0)&(acc<=mrr+1e-10)&(mrr<=1))
    np.testing.assert_allclose(acc*150,np.rint(acc*150),atol=1e-10,rtol=0)


def contrasts(main):
    """Keep accuracy differences in correct-target counts until aggregation."""
    validate(main)
    delta={}
    for a,arch in enumerate(ARCHS):
        for j,t in enumerate(STEPS):
            y=main[:,:,a,:,j]
            for l,r in ((0,1),(2,1),(0,2)):
                name=f'{arch}-{t}-{VARIANTS[l]}-{VARIANTS[r]}'
                lhs,rhs=y[:,:,l],y[:,:,r]
                for m,metric in enumerate(METRICS[:2]):
                    delta[name,metric]=lhs[...,m]-rhs[...,m]
                delta[name,'accuracy']=np.rint(rhs[...,2]*150)-np.rint(lhs[...,2]*150)
    assert len(delta)==90
    return list(delta),np.stack(list(delta.values()))


def scores(x):
    return dict(zip(METRICS, x), ppl=np.exp(x[0]))


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x document array."""
    docs = delta.shape[-1]
    assert delta.shape == (90, 6, 4, docs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(90*24, docs))
    draws = np.empty((n, 90))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, docs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 90, 24)
        draws[j:j+k] = np.einsum('btc,bc->bt', v, cell[j:j+k])/(24*docs)
    return draws


def identity(s, o):
    return dict(start=s, seed=54901+s, order=o)


def tables(main, n=DRAWS):
    keys, delta = contrasts(main)
    unit=np.array([150 if m=='accuracy' else 1 for _,m in keys])
    lo,hi=np.quantile(resample(delta,n),[TAIL,1-TAIL],axis=0,method='linear')/unit
    tests, paired, margins = [], [], []
    for j, (label, metric) in enumerate(keys):
        key = dict(contrast=label, metric=metric)
        x = delta[j].sum(-1)
        scale=unit[j]*delta.shape[-1]
        counts = {}
        for name, vals in [('start', x.mean(1)), ('order', x.mean(0)), ('cell', x.ravel())]:
            counts['positive_'+name+'s'] = int((vals > 0).sum())
            counts['negative_'+name+'s'] = int((vals < 0).sum())
            if name != 'cell':
                for i, val in enumerate(vals):
                    margins.append(dict(**key, axis=name, index=i, estimate=val/scale))
        tests.append(dict(**key, estimate=x.mean()/scale, lo=lo[j], hi=hi[j], **counts))
        for s, o in np.ndindex(6, 4):
            paired.append(dict(**key, **identity(s, o), estimate=x[s, o]/scale))
    means, cells = [], []
    m = main.mean(-2)
    for j, k, t in np.ndindex(2, 3, 5):
        key = dict(arch=ARCHS[j], step=STEPS[t], variant=VARIANTS[k])
        values = m[:, :, j, k, t]
        means.append(dict(**key, **scores(values.mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(**key, **identity(s, o), **scores(values[s, o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins)


def self_test():
    x=np.empty((6,4,2,3,5,17,4))
    # Ordinary > displaced > direct in loss. Reverse the rank direction.
    for a,k,t in np.ndindex(2,3,5):
        val=(a*5+t+1)*[3,0,1][k]
        x[:,:,a,k,t]=[5.+val/512,2.-val/1024,(45-val)/150,.5]
    out=tables(x,31)
    assert {k:len(v) for k,v in out.items()}==dict(tests=90,scores=30,cells=720,contrasts=2160,margins=900)
    expected={'ordinary-direct':3,'displaced-direct':1,'ordinary-displaced':2}
    for r in out['tests']:
        arch,t,name=r['contrast'].split('-',2)
        v=expected[name]*(5*ARCHS.index(arch)+STEPS.index(int(t))+1)
        v*=dict(cal=1/512,logrank=-1/1024,accuracy=1/150)[r['metric']]
        np.testing.assert_allclose([r['estimate'],r['lo'],r['hi']],v,atol=1e-15,rtol=0)
    # Exact document-level cancellation should remain a tie.
    x[...,2]=30/150
    x[:,:,:,1,:,0,2]=31/150
    x[:,:,:,1,:,1,2]=29/150
    for row in tables(x,19)['tests']:
        if row['metric']=='accuracy':
            assert row['estimate']==row['positive_cells']==row['negative_cells']==0
    n=29
    z=np.random.default_rng(147).normal(size=(90,6,4,17))
    g=np.random.default_rng(RNG_SEED)
    ix=[g.integers(k,size=(n,k)) for k in (6,4,17)]
    direct=[z.take(s,1).take(o,2).take(d,3).mean((1,2,3)) for s,o,d in zip(*ix)]
    for chunk in [1,9,n]:
        np.testing.assert_allclose(resample(z,n,chunk),direct,rtol=0,atol=1e-12)
    print('Passed 90 contrast directions, exact accuracy ties, pairing and crossed resampling.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        from replay import load
        main = load()
        assert main.shape==(6,4,2,3,5,1024,4)
        for name, rows in tables(main).items():
            with open(name+'.csv','w',newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

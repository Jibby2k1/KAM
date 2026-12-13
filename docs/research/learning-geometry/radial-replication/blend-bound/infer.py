"""Frozen count-mixture comparisons. See STATS.md for scope and orientation."""
import csv
import io
import hashlib
from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot', 'radial')
VARIANTS = ('unused','fixedOrdinary','fixedDirect','fixedRolled','devOrdinary','devDirect','devRolled')
METRICS = ('cal', 'logrank', 'accuracy', 'mrr')
DRAWS = 50000
RNG_SEED = 52177
TAIL = .025 / 72


def validate(x):
    assert x.shape == (6,4,2,7,x.shape[-2],4) and x.shape[-2] > 0
    assert x.dtype == np.float64 and np.isfinite(x).all()
    cal, lr, acc, mrr = np.moveaxis(x,-1,0)
    assert np.all((lr >= 0) & (lr <= cal + 1e-10) & (lr <= np.log(2046)+1e-10))
    assert np.all((acc >= 0) & (acc <= mrr+1e-10) & (mrr <= 1))
    assert np.all(x[:,:,:,0] == x[0,0,0,0])
def contrasts(main):
    validate(main)
    delta = {}
    for i,arch in enumerate(ARCHS):
        for deployment,offset in [('dev',4),('fixed',1)]:
            ordinary,direct,rolled = np.moveaxis(main[:,:,i,offset:offset+3],2,0)
            for label,d in [('ordinary-direct',ordinary-direct),('rolled-direct',rolled-direct),
                            ('ordinary-rolled',ordinary-rolled)]:
                for col,m in enumerate(METRICS[:3]):
                    delta[f'{arch}-{deployment}-{label}',m] = d[...,col]*(-1 if col==2 else 1)
    return list(delta), np.stack(list(delta.values()))


def trajectories(weights):
    assert weights.shape==(6,4,2,2,9,2) and np.isfinite(weights).all()
    assert np.all(weights>=0) and np.all(weights[...,0]<=1) and np.all(weights[...,1]<=.500001)
    steps = (0,32,128,512,1024,1536,2048,3072,4096)
    cells, totals = [],[]
    for a,v,j in np.ndindex(2,2,9):
        key = dict(arch=ARCHS[a],variant=('direct','rolled')[v],step=steps[j])
        values = weights[:,:,a,v,j]
        mean,avg_sd = values.mean(axis=(0,1))
        totals.append(dict(**key,mean=mean,mean_within_fit_sd=avg_sd))
        for s,o in np.ndindex(6,4):
            cells.append(dict(**key,**identity(s,o),mean=values[s,o,0],sd=values[s,o,1]))
    return dict(weights=totals,weight_cells=cells)


def scores(x):
    return dict(zip(METRICS, x), ppl=np.exp(x[0]))


NCALL = 166
GROUP_SHA = 'b467a6cefa6ae752823f261acbf7e99d97a9ee0393dcef7e4746273c366338fe'


def _groups():
    path = Path(__file__).resolve().parent.parent/'xpieceheadtransfer-v1/intake/fresh-group.npy'
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==GROUP_SHA
    g = np.load(io.BytesIO(b),allow_pickle=False)
    assert g.shape==(1024,) and g.dtype.kind in 'iu'
    assert np.array_equal(np.unique(g),np.arange(NCALL))
    assert np.array_equal(g[::2],g[1::2])
    assert np.max(np.bincount(g))<=20
    return g


def _aggregate(delta):
    """Return per-call sums over original works and call sizes in works."""
    x = np.asarray(delta,dtype=np.float64)
    assert x.shape == (36,6,4,1024) and np.isfinite(x).all()
    group = _groups() if NCALL==166 else np.arange(1024)
    keys = group
    order = np.argsort(keys,kind='stable')
    starts = np.r_[0,np.cumsum(np.bincount(keys))[:-1]]
    sums = np.add.reduceat(np.take(x,order,axis=-1),starts,axis=-1)
    return sums,np.bincount(group)


def resample(delta,n=50000,chunk=512):
    """Return n by tests paired draws. Recreate exactly the same stream per family."""
    assert n>0 and chunk>0
    sums,sizes = _aggregate(delta)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weight(rows,width):
        ix = rng.integers(width,size=(rows,width),dtype=np.int64)
        ix += width*np.arange(rows)[:,None]
        return np.bincount(ix.ravel(),minlength=rows*width).reshape(rows,width)

    tests = len(sums)
    s = weight(n,6)
    o = weight(n,4)
    pairs = (s[:,:,None]*o[:,None,:]).reshape(n,24)
    mat = np.ascontiguousarray(sums.reshape(tests*24,NCALL))
    result = np.empty((n,tests))
    for i in range(0,n,chunk):
        k = min(n-i,chunk)
        calls = weight(k,NCALL)
        denom = (calls@sizes)*24
        v = (calls.astype(float)@mat.T).reshape(k,tests,24)
        result[i:i+k] = np.einsum('ktc,kc->kt',v,pairs[i:i+k])/denom[:,None]
    return result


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
    m = main.mean(-2)
    for j, k in np.ndindex(2, 7):
        if k==0:continue
        key = dict(arch=ARCHS[j], variant=VARIANTS[k])
        values = m[:, :, j, k]
        means.append(dict(**key, **scores(values.mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(**key, **identity(s, o), **scores(values[s, o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins)


def self_test():
    docs = 1024
    main = np.empty((6,4,2,7,docs,4))
    main[...] = [4., 2., .25, .5]
    expected = {}
    for a, arch in enumerate(ARCHS):
        k = (a+1)/128
        offsets = k*np.array([0,8,1,4,3,-1,-2])
        main[:,:,a] += offsets[:,None,None]*np.array([1.,-.5,-1.,0.])
        for dep,values in [('dev',[4,-1,5]), ('fixed',[7,3,4])]:
            for label,effect in zip(['ordinary-direct','rolled-direct','ordinary-rolled'],values):
                for metric,scale in zip(METRICS,[1.,-.5,1.]):
                    expected[f'{arch}-{dep}-{label}',metric] = k*effect*scale
    out = tables(main, 101)
    assert {k:len(v) for k,v in out.items()} == dict(
        tests=36,scores=12,cells=288,contrasts=864,margins=360)
    for row in out['tests']:
        target = expected.pop((row['contrast'],row['metric']))
        assert row['lo'] == row['estimate'] == row['hi'] == target
    assert not expected
    history = trajectories(np.full((6,4,2,2,9,2),.2))
    assert len(history['weights'])==36 and len(history['weight_cells'])==864
    n = 17
    x = np.random.default_rng(12).normal(size=(36, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    calls = g.integers(166, size=(n,166))
    group = _groups()
    documents = [np.concatenate([np.flatnonzero(group==c) for c in row]) for row in calls]
    assert len(set(map(len,documents))) > 1
    direct = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), direct, rtol=0, atol=1e-13)
    assert TAIL == .05/144
    print('All 36 contrast directions, direct crossed resampling and unequal call sizes passed.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        from replay import panels
        def write(name,rows):
            with open(name+'.csv','w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        data,cert=panels()
        write('certificates',cert)
        for panel,values in data.items():
            NCALL=166 if panel=='cordis' else 1024
            for name,rows in tables(values).items():write(panel+'_'+name,rows)

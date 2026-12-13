"""Frozen count-mixture comparisons. See PLAN.md for scope and orientation."""
import csv
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot', 'radial')
VARIANTS = ('count','ordinary','proper','hybrid','mixOrdinary','mixProper','mixHybrid')
METRICS = ('cal', 'logrank', 'accuracy', 'mrr')
DRAWS = 50000
RNG_SEED = 51177
TAIL = .025 / 36


def validate(x):
    assert x.shape == (6,4,2,7,x.shape[-2],4) and x.shape[-2] > 0
    assert x.dtype == np.float64 and np.isfinite(x).all()
    cal, lr, acc, mrr = np.moveaxis(x,-1,0)
    assert np.all((lr >= 0) & (lr <= cal + 1e-10) & (lr <= np.log(2046)+1e-10))
    assert np.all((acc >= 0) & (acc <= mrr+1e-10) & (mrr <= 1))
    assert np.all(x[:,:,:,0] == x[0,0,0,0])
    for neural, mix in [(1,4), (2,5), (3,6)]:
        assert np.all(cal[:,:,:,mix] <= (cal[:,:,:,0]+cal[:,:,:,neural])/2+1e-10)


def reproduce(main, rows):
    validate(main)
    means = main.mean(axis=-2)
    mapping = {'count':0, 'CC-C':1, 'mixCC':4}
    pending = set(np.ndindex(6,4,2,3))
    for r in rows:
        v = r['variant']
        if v not in mapping:
            continue
        s,o,a = int(r['start']),int(r['order']),ARCHS.index(r['arch'])
        assert int(r['seed']) == 50411+s
        pending.remove((s,o,a,list(mapping).index(v)))
        np.testing.assert_allclose(means[s,o,a,mapping[v]], [float(r[m]) for m in METRICS],
                                   atol=1e-10, rtol=0)
    assert not pending


def contrasts(main):
    validate(main)
    delta = {}
    for i,arch in enumerate(ARCHS):
        for deployment,offset in [('mix',4),('neural',1)]:
            ordinary,proper,hybrid = np.moveaxis(main[:,:,i,offset:offset+3],2,0)
            for label,d in [('ordinary-proper',ordinary-proper),('hybrid-proper',hybrid-proper),
                            ('ordinary-hybrid',ordinary-hybrid)]:
                for col,m in enumerate(METRICS[:3]):
                    delta[f'{arch}-{deployment}-{label}',m] = d[...,col]*(-1 if col==2 else 1)
    return list(delta), np.stack(list(delta.values()))


def trajectories(weights):
    assert weights.shape==(6,4,2,2,9,2) and np.isfinite(weights).all()
    assert np.all(weights>=0) and np.all(weights[...,0]<=1) and np.all(weights[...,1]<=.500001)
    steps = (0,32,128,512,1024,1536,2048,3072,4096)
    cells, totals = [],[]
    for a,v,j in np.ndindex(2,2,9):
        key = dict(arch=ARCHS[a],variant=('proper','hybrid')[v],step=steps[j])
        values = weights[:,:,a,v,j]
        mean,avg_sd = values.mean(axis=(0,1))
        totals.append(dict(**key,mean=mean,mean_within_fit_sd=avg_sd))
        for s,o in np.ndindex(6,4):
            cells.append(dict(**key,**identity(s,o),mean=values[s,o,0],sd=values[s,o,1]))
    return dict(weights=totals,weight_cells=cells)


def scores(x):
    return dict(zip(METRICS, x), ppl=np.exp(x[0]))


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x document array."""
    docs = delta.shape[-1]
    assert delta.shape == (36, 6, 4, docs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(36*24, docs))
    draws = np.empty((n, 36))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, docs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 36, 24)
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
    m = main.mean(-2)
    for j, k in np.ndindex(2, 7):
        key = dict(arch=ARCHS[j], variant=VARIANTS[k])
        values = m[:, :, j, k]
        means.append(dict(**key, **scores(values.mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(**key, **identity(s, o), **scores(values[s, o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins)


def self_test():
    docs = 7
    main = np.empty((6,4,2,7,docs,4))
    main[...] = [4., 2., .25, .5]
    expected = {}
    for a, arch in enumerate(ARCHS):
        k = (a+1)/128
        offsets = k*np.array([0,8,1,4,3,-1,-2])
        main[:,:,a] += offsets[:,None,None]*np.array([1.,-.5,-1.,0.])
        for dep,values in [('mix',[4,-1,5]), ('neural',[7,3,4])]:
            for label,effect in zip(['ordinary-proper','hybrid-proper','ordinary-hybrid'],values):
                for metric,scale in zip(METRICS,[1.,-.5,1.]):
                    expected[f'{arch}-{dep}-{label}',metric] = k*effect*scale
    out = tables(main, 101)
    assert {k:len(v) for k,v in out.items()} == dict(
        tests=36,scores=14,cells=336,contrasts=864,margins=360)
    for row in out['tests']:
        target = expected.pop((row['contrast'],row['metric']))
        assert row['lo'] == row['estimate'] == row['hi'] == target
    assert not expected
    history = trajectories(np.full((6,4,2,2,9,2),.2))
    assert len(history['weights'])==36 and len(history['weight_cells'])==864
    old = {'count':'count','ordinary':'CC-C','mixOrdinary':'mixCC'}
    rows = [dict(r,variant=old[r['variant']]) for r in out['cells'] if r['variant'] in old]
    reproduce(main,rows)
    rows[0]['cal'] += 1e-5
    try:
        reproduce(main,rows)
    except AssertionError:
        pass
    else:
        raise AssertionError('Missed baseline corruption')
    n = 103
    x = np.random.default_rng(12).normal(size=(36, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    documents = g.integers(docs, size=(n, docs))
    proper = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), proper, rtol=0, atol=1e-13)
    assert TAIL == .05/72
    print('All 36 contrast directions, direct crossed resampling and reproduction checks passed.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        from replay import verified
        main,weights = verified()
        assert main.shape==(6,4,2,7,1024,4)
        with open('../xpiececountmix-v1/cells.csv') as f:
            reproduce(main,csv.DictReader(f))
        print('Reproduced all 144 archived count, ordinary and deployed blend control cells.')
        for name, rows in {**tables(main),**trajectories(weights)}.items():
            with open(name+'.csv','w',newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

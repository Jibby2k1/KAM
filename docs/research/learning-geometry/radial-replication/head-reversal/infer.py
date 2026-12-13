"""Distant-value interventions. Resample pairs of reports, never single reports."""
import csv
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Enable assertions.')

ARCHS = ('dot','radial')
INTERVENTIONS = ('own','raw-least','raw-most','matched-least','matched-most',
                 'reverse-least','reverse-most','suppress-least','suppress-most','suppress-all')
EFFECTS = INTERVENTIONS[1:]+('odd-least','odd-most','even-least','even-most','odd-gap','even-gap')
INTERACTIONS = ('odd-least','even-least','odd-gap','even-gap')
DRAWS = 50000
RNG_SEED = 51479
TAIL = .025/136


def validate(x):
    n = x.shape[-2]
    assert x.shape == (6,4,2,2,10,n,2) and n>0 and n%2==0
    assert x.dtype == np.float64 and np.isfinite(x).all()
    assert np.all((x[...,1]>=0) & (x[...,1] <= x[...,0]+1e-10))
    np.testing.assert_array_equal(x[:,:,:,0,0], x[:,:,:,1,0])


def contrasts(main):
    validate(main)
    pairs = main.reshape(*main.shape[:-2], -1, 2, 2).mean(-2)
    delta = {}
    for j, arch in enumerate(ARCHS):
        for l in (1,2):
            edits = np.moveaxis(pairs[:,:,j,l-1],2,0)
            costs = edits[1:]-edits[0]
            odd=(costs[2:4]-costs[4:6])/2
            even=(costs[2:4]+costs[4:6])/2
            values = (*costs,*odd,*even,odd[0]-odd[1],even[0]-even[1])
            for effect, value in zip(EFFECTS, values):
                for col, metric in enumerate(('cal','logrank')):
                    delta[f'{arch}-{l}-{effect}',metric] = value[...,col]
        for e in INTERACTIONS:
            for m in ('cal','logrank'):
                delta[f'{arch}-layer-{e}',m] = delta[f'{arch}-2-{e}',m]-delta[f'{arch}-1-{e}',m]
    return list(delta), np.stack(list(delta.values()))


def reproduce(main,rows):
    validate(main)
    refs = {'own':0,'remote-least':1,'remote-most':2,'suppress':9}
    remaining = set(np.ndindex(6,4,2,2,4))
    means = main.mean(-2)
    for r in rows:
        if r['intervention'] not in refs:
            continue
        key = int(r['start']),int(r['order']),ARCHS.index(r['arch']),int(r['layer'])-1
        remaining.remove(key+(list(refs).index(r['intervention']),))
        assert int(r['seed'])==50111+key[0]
        np.testing.assert_allclose(means[key+(refs[r['intervention']],)],
                                   [float(r['cal']),float(r['logrank'])],rtol=0,atol=1e-10)
    assert not remaining


def geometry(g):
    assert g.shape==(6,4,2,2,7,g.shape[-1]) and g.shape[-1]>0 and np.isfinite(g).all()
    assert np.all(g[...,:6,:]>=0) and np.all(g[...,3:6,:]<=1+1e-10)
    assert np.all(g[...,2,:]<=g[...,:2,:].min(axis=-2)+1e-10)
    assert np.all(abs(g[...,6,:])<=g[...,5,:]+1e-10)
    def ratio(num,den):
        return num/den if den>1e-10 else None
    def summarize(values):
        a,b,m,sa,sb,both,cos = values
        return dict(raw_least=a,raw_most=b,common=m,scale_least=sa,scale_most=sb,
                    retained_least=ratio(m,a),retained_most=ratio(m,b),
                    active=both,cosine_active=ratio(cos,both))
    cells,summary = [],[]
    means = g.mean(-1)
    for a,l in np.ndindex(2,2):
        info = dict(arch=ARCHS[a],layer=l+1)
        values = means[:,:,a,l]
        summary.append(dict(**info,**summarize(values.mean((0,1)))))
        for i,j in np.ndindex(6,4):
            cells.append(dict(**info,**identity(i,j),**summarize(values[i,j])))
    return dict(geometry=summary,geometry_cells=cells)


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x pair array."""
    pairs = delta.shape[-1]
    assert delta.shape == (136, 6, 4, pairs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(136*24, pairs))
    draws = np.empty((n, 136))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, pairs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 136, 24)
        draws[j:j+k] = np.einsum('btc,bc->bt', v, cell[j:j+k])/(24*pairs)
    return draws


def scores(x):
    cal, logrank = x
    return dict(cal=cal, ppl=np.exp(cal), logrank=logrank)


def identity(s, o):
    return dict(start=s, seed=50111+s, order=o)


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
    for a,l,h in np.ndindex(2,2,10):
        group = dict(arch=ARCHS[a],layer=l+1,intervention=INTERVENTIONS[h])
        v = m[:,:,a,l,h]
        means.append(dict(**group, **scores(v.mean((0,1)))))
        for s,o in np.ndindex(6,4):
            cells.append(dict(**group,**identity(s,o),**scores(v[s,o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins)


def self_test():
    main = np.empty((6,4,2,2,10,14,2))
    main[...] = [4.,2.]
    expected = {}
    # Raw gap 5, matched gap 3, sham gap -1, suppression gap 6.
    amounts = dict(zip(EFFECTS,[9,4,5,2,1,2,5,-1,8,2,0,3,2,2,1]))
    for a,arch in enumerate(ARCHS):
        for l in (1,2):
            for col,(metric,scale) in enumerate([('cal',1.),('logrank',-.5)]):
                k = (1-3*a)*scale/64
                main[:,:,a,l-1,:,:,col] += l*k*np.array([0,9,4,5,2,1,2,5,-1,8])[:,None]
                for e,v in amounts.items():
                    expected[f'{arch}-{l}-{e}',metric] = v*k*l
                for e in INTERACTIONS:
                    expected[f'{arch}-layer-{e}',metric] = amounts[e]*k
    out = tables(main,101)
    assert {k:len(v) for k,v in out.items()} == dict(
        tests=136,scores=40,cells=960,contrasts=3264,margins=1360)
    for r in out['tests']:
        target = expected.pop((r['contrast'],r['metric']))
        assert r['estimate']==r['lo']==r['hi']==target
    assert not expected
    mapping = {'own':'own','raw-least':'remote-least','raw-most':'remote-most','suppress-all':'suppress'}
    refs = [dict(r,intervention=mapping[r['intervention']]) for r in out['cells']
            if r['intervention'] in mapping]
    reproduce(main,refs)
    g = np.zeros((6,4,2,2,7,14))
    assert geometry(g)['geometry'][0]['cosine_active'] is None
    g[...,:7] = np.array([2.,1.,1.,.5,1.,1.,-.25])[:,None]
    z = geometry(g)['geometry'][0]
    assert z['cosine_active']==-.25 and z['active']==.5 and z['retained_least']==.5
    before = contrasts(main)[1]
    main[0,0,0,0,1,2,0] += .5
    main[0,0,0,0,1,3,0] -= .5
    np.testing.assert_array_equal(contrasts(main)[1],before)
    main[0,0,0,0,1,3,0] += 1.
    keys, after = contrasts(main)
    i = keys.index(('dot-1-raw-least','cal'))
    assert after[i,0,0,1] == before[i,0,0,1]+.5
    n, docs = 103, 7
    x = np.random.default_rng(12).normal(size=(136, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    documents = g.integers(docs, size=(n, docs))
    direct = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), direct, rtol=0, atol=1e-13)
    assert TAIL==.05/272
    print('136 contrast signs, exchange pairs, controls, zero norms, cosines and product draws passed.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test.')
    else:
        from replay import verified
        main, sizes = verified()
        assert main.shape == (6,4,2,2,10,1024,2)
        with open('../xpiecedistant-v1/cells.csv') as f:
            reproduce(main,csv.DictReader(f))
        print('All 384 archived baseline cells matched.')
        for name, rows in {**tables(main), **geometry(sizes)}.items():
            with open(name+'.csv','w',newline='') as f:
                w = csv.DictWriter(f,fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

"""Distant-value interventions. Resample pairs of reports, never single reports."""
import csv
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Enable assertions.')

ARCHS = ('dot','radial')
INTERVENTIONS = ('own','remote-least','remote-most','recent-least','recent-most','suppress')
EFFECTS = INTERVENTIONS[1:] + ('head-gap','region-gap','specificity')
INTERACTIONS = ('remote-least','head-gap','region-gap','suppress')
DRAWS = 50000
RNG_SEED = 50977
TAIL = .025/80


def validate(x):
    n = x.shape[-2]
    assert x.shape == (6,4,2,2,6,n,2) and n>0 and n%2==0
    assert x.dtype == np.float64 and np.isfinite(x).all()
    assert np.all((x[...,1]>=0) & (x[...,1] <= x[...,0]+1e-10))
    np.testing.assert_array_equal(x[:,:,:,0,0], x[:,:,:,1,0])


def contrasts(main):
    validate(main)
    pairs = main.reshape(*main.shape[:-2], -1, 2, 2).mean(-2)
    delta = {}
    for j, arch in enumerate(ARCHS):
        for l in (1,2):
            own, rl, rm, nl, nm, suppress = np.moveaxis(pairs[:,:,j,l-1], 2, 0)
            values = (rl-own, rm-own, nl-own, nm-own, suppress-own,
                      rl-rm, rl-nl, (rl-rm)-(nl-nm))
            for effect, value in zip(EFFECTS, values):
                for col, metric in enumerate(('cal','logrank')):
                    delta[f'{arch}-{l}-{effect}',metric] = value[...,col]
        for e in INTERACTIONS:
            for m in ('cal','logrank'):
                delta[f'{arch}-layer-{e}',m] = delta[f'{arch}-2-{e}',m]-delta[f'{arch}-1-{e}',m]
    return list(delta), np.stack(list(delta.values()))


def reproduce(main, rows):
    validate(main)
    remaining = set(np.ndindex(6,4,2))
    means = main[:,:,:,0,0].mean(-2)
    for r in rows:
        if r['context']!='recent' or r['variant']!='plain':
            continue
        key = int(r['start']), int(r['order']), ARCHS.index(r['arch'])
        remaining.remove(key)
        assert int(r['seed'])==50111+key[0]
        np.testing.assert_allclose(means[key], [float(r['cal']),float(r['logrank'])],
                                   atol=1e-10, rtol=0)
    assert not remaining


def mass_tables(x,dev,held):
    validate(x)
    assert dev.shape == (6,4,2,2,3) and held.shape == dev.shape+(x.shape[-2],)
    for z in (dev,held):
        assert np.isfinite(z).all() and np.all((z>=0)&(z<=1+1e-6))
    idx = np.argsort(dev,axis=-1,kind='stable')
    reports = held.mean(-1)
    m = x.mean(-2)
    costs = m[...,1:5,:]-m[...,:1,:]
    ranks, details, summary = [], [], []
    for j, l in np.ndindex(2,2):
        info = dict(arch=ARCHS[j],layer=l+1)
        for s, o in np.ndindex(6,4):
            for rank, head in enumerate(idx[s,o,j,l]):
                v = reports[s,o,j,l,head]
                ranks.append(dict(**info,**identity(s,o),rank=rank,head=head,
                                  dev_recent=dev[s,o,j,l,head],recent=v,remote=1-v))
        for h, label in enumerate(INTERVENTIONS[1:5]):
            group = dict(**info,intervention=label)
            vals = costs[:,:,j,l,h]
            sel = idx[:,:,j,l,2*(h%2)]
            recent = np.take_along_axis(reports[:,:,j,l],sel[...,None],axis=-1)[...,0]
            mass = (1-recent) if h<2 else recent
            ok = mass>=.01
            for s,o in np.ndindex(6,4):
                cost = vals[s,o]
                norm = cost/mass[s,o] if ok[s,o] else (None,None)
                details.append(dict(**group,**identity(s,o),head=sel[s,o],mass=mass[s,o],
                                    cal=cost[0],logrank=cost[1],cal_per_mass=norm[0],
                                    logrank_per_mass=norm[1]))
            norm = (vals[ok]/mass[ok,None]).mean(0) if ok.any() else (None,None)
            summary.append(dict(**group,mass=mass.mean(),eligible=int(ok.sum()),fits=24,
                                cal_per_mass=norm[0],logrank_per_mass=norm[1]))
    return dict(heads=ranks,mass_cells=details,mass=summary)


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x pair array."""
    pairs = delta.shape[-1]
    assert delta.shape == (80, 6, 4, pairs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(80*24, pairs))
    draws = np.empty((n, 80))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, pairs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 80, 24)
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
    for a,l,h in np.ndindex(2,2,6):
        group = dict(arch=ARCHS[a],layer=l+1,intervention=INTERVENTIONS[h])
        v = m[:,:,a,l,h]
        means.append(dict(**group, **scores(v.mean((0,1)))))
        for s,o in np.ndindex(6,4):
            cells.append(dict(**group,**identity(s,o),**scores(v[s,o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins)


def self_test():
    main = np.empty((6,4,2,2,6,14,2))
    main[...] = [4.,2.]
    expected = {}
    amounts = dict(zip(EFFECTS,[9,4,3,1,-2,5,6,3]))
    for a, arch in enumerate(ARCHS):
        for l in (1,2):
            for col, (metric,scale) in enumerate([('cal',1.),('logrank',-.5)]):
                k = (1-3*a)*scale/64
                main[:,:,a,l-1,:,:,col] += l*k*np.array([0,9,4,3,1,-2])[:,None]
                for e,v in amounts.items():
                    expected[f'{arch}-{l}-{e}',metric] = v*k*l
                for e in INTERACTIONS:
                    expected[f'{arch}-layer-{e}',metric] = amounts[e]*k
    out = tables(main,101)
    assert {k:len(v) for k,v in out.items()} == dict(
        tests=80,scores=24,cells=576,contrasts=1920,margins=800)
    for r in out['tests']:
        target = expected.pop((r['contrast'],r['metric']))
        assert r['estimate']==r['lo']==r['hi']==target
    assert not expected
    refs = [dict(r,context='recent',variant='plain') for r in out['cells']
            if r['layer']==1 and r['intervention']=='own']
    reproduce(main,refs)
    dev = np.zeros((6,4,2,2,3))+[.8,.2,.8]
    held = np.zeros(dev.shape+(14,))+np.array([.5,1.,.2])[:,None]
    result = mass_tables(main,dev,held)
    assert [v['head'] for v in result['heads'][:3]]==[1,0,2]
    assert result['mass'][0]['eligible']==0 and result['mass'][0]['cal_per_mass'] is None
    np.testing.assert_allclose(result['mass'][1]['cal_per_mass'], (4/64)/.8)
    before = contrasts(main)[1]
    main[0,0,0,0,1,2,0] += .5
    main[0,0,0,0,1,3,0] -= .5
    np.testing.assert_array_equal(contrasts(main)[1],before)
    main[0,0,0,0,1,3,0] += 1.
    keys, after = contrasts(main)
    i = keys.index(('dot-layer-remote-least','cal'))
    assert after[i,0,0,1] == before[i,0,0,1]-.5
    n, docs = 103, 7
    x = np.random.default_rng(12).normal(size=(80, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    documents = g.integers(docs, size=(n, docs))
    direct = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), direct, rtol=0, atol=1e-13)
    assert TAIL==.05/160
    print('80 contrast signs, exchange pairs, controls, head ties, mass cutoff and product draws passed.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test.')
    else:
        from replay import verified
        main, dev, held = verified()
        assert main.shape == (6,4,2,2,6,1024,2)
        with open('../xpiecepriorrange-v1/cells.csv') as f:
            reproduce(main,csv.DictReader(f))
        print('All 48 archived baseline cells matched.')
        for name, rows in {**tables(main), **mass_tables(main,dev,held)}.items():
            with open(name+'.csv','w',newline='') as f:
                w = csv.DictWriter(f,fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

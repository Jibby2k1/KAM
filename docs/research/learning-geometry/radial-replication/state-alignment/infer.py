"""Reciprocal alignment analysis. See PLAN.md for the directional conventions."""
import csv
import sys
import numpy as np

WIDTHS = (192, 384)
RECIPIENTS = ('CC', 'CS')
ARCHS = ('dot', 'radial')
INTERVENTIONS = ('own', 'identity', 'aligned', 'sham')
DRAWS = 50000
RNG_SEED = 50877
TAIL = .025 / 88


if not __debug__:
    raise RuntimeError('Enable assertions.')

INTERACTIONS = ('insertion', 'removal', 'cc-identity', 'cs-identity')


def validate(main):
    n = main.shape[-2]
    assert main.shape == (6, 4, 2, 2, 2, 4, n, 2) and n > 0
    assert main.dtype == np.float64 and np.isfinite(main).all()
    cal, lr = np.moveaxis(main, -1, 0)
    assert np.all((lr >= 0) & (lr <= cal + 1e-10))


def contrasts(main):
    validate(main)
    delta = {}
    for i, width in enumerate(WIDTHS):
        for j, arch in enumerate(ARCHS):
            cc, cs = np.moveaxis(main[:, :, i, j], 2, 0)
            co, ci, ca, ch = np.moveaxis(cc, 2, 0)
            so, si, sa, sh = np.moveaxis(cs, 2, 0)
            by_effect = {
                'total': co-so,
                'direct-insertion': co-ci,
                'direct-removal': si-so,
                'insertion': co-ca,
                'removal': sa-so,
                'cc-identity': ci-ca,
                'cs-identity': si-sa,
                'cc-sham': ch-ca,
                'cs-sham': sh-sa,
            }
            for label, d in by_effect.items():
                for col, metric in enumerate(('cal', 'logrank')):
                    delta[f'{width}-{arch}-{label}', metric] = d[..., col]
    for arch in ARCHS:
        for name in INTERACTIONS:
            for metric in ('cal', 'logrank'):
                tail = f'-{arch}-{name}'
                delta['width'+tail, metric] = delta['384'+tail, metric]-delta['192'+tail, metric]
    return list(delta), np.stack(list(delta.values()))


def reproduce(main, rows):
    validate(main)
    remaining = set(np.ndindex(6, 4, 2, 2, 2, 2))
    m = main.mean(-2)
    for r in rows:
        if r['intervention'] in ('plus', 'minus'):
            continue
        s, o = int(r['start']), int(r['order'])
        assert int(r['seed']) == 50111+s
        key = (s, o, WIDTHS.index(int(r['width'])), ARCHS.index(r['arch']),
               RECIPIENTS.index(r['recipient']), ('own','donor').index(r['intervention']))
        remaining.remove(key)
        np.testing.assert_allclose(m[key], [float(r['cal']), float(r['logrank'])],
                                   rtol=0, atol=1e-10)
    assert not remaining


def geometry(g):
    assert g.shape == (6,4,2,2,3,512) and g.dtype == np.float64
    assert np.isfinite(g).all() and (g >= 0).all()
    means, cells = [], []
    for i, j in np.ndindex(2,2):
        key = dict(width=WIDTHS[i], arch=ARCHS[j])
        v = g[:, :, i, j].mean(-1)
        for s, o in np.ndindex(6,4):
            cells.append(dict(**key, **identity(s,o), **dict(zip(INTERVENTIONS[1:], v[s,o]))))
        means.append(dict(**key, **dict(zip(INTERVENTIONS[1:], v.mean((0,1))))))
    return dict(geometry=means, geometry_cells=cells)


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x document array."""
    docs = delta.shape[-1]
    assert delta.shape == (88, 6, 4, docs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(88*24, docs))
    draws = np.empty((n, 88))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, docs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 88, 24)
        draws[j:j+k] = np.einsum('btc,bc->bt', v, cell[j:j+k])/(24*docs)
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
    for i, j, k in np.ndindex(2, 2, 2):
        key = dict(width=WIDTHS[i], arch=ARCHS[j], recipient=RECIPIENTS[k])
        a = m[:, :, i, j, k]
        for h, intervention in enumerate(INTERVENTIONS):
            group = dict(**key, intervention=intervention)
            values = a[:, :, h]
            means.append(dict(**group, **scores(values.mean((0, 1)))))
            for s, o in np.ndindex(6, 4):
                cells.append(dict(**group, **identity(s, o), **scores(values[s, o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins)


def self_test():
    docs = 7
    main = np.empty((6, 4, 2, 2, 2, 4, docs, 2))
    main[...] = [5., 2.]
    expected = {}
    for i, width in enumerate(WIDTHS):
        for j, arch in enumerate(ARCHS):
            k = (1+2*i+j)*(-1)**j/32
            key = f'{width}-{arch}'
            for col, (metric, scale) in enumerate([('cal', 1.), ('logrank', -.5)]):
                offsets = scale*k*np.array([[9, 4, 10, 12], [1, 3, 8, 6]])
                main[:, :, i, j, :, :, :, col] += offsets[:, :, None]
                effects = {'total':8, 'direct-insertion':5, 'direct-removal':2, 'insertion':-1,
                           'removal':7, 'cc-identity':-6, 'cs-identity':-5,
                           'cc-sham':2, 'cs-sham':-2}
                for effect, amount in effects.items():
                    value = amount*k*scale
                    expected[key+'-'+effect, metric] = value
                    if i and effect in INTERACTIONS:
                        expected['width-'+arch+'-'+effect, metric] = amount*2*(-1)**j/32*scale
    out = tables(main, 101)
    assert {k: len(v) for k, v in out.items()} == dict(
        tests=88, scores=32, cells=768, contrasts=2112, margins=880)
    for row in out['tests']:
        target = expected.pop((row['contrast'], row['metric']))
        assert row['lo'] == row['estimate'] == row['hi'] == target
        key = 'positive_' if target > 0 else 'negative_'
        assert [row[key+x] for x in ('cells', 'starts', 'orders')] == [24, 6, 4]
    assert not expected
    old = [dict(r, intervention='donor' if r['intervention']=='identity' else 'own')
           for r in out['cells'] if r['intervention'] in ('own','identity')]
    reproduce(main,old)
    g = geometry(np.ones((6,4,2,2,3,512)))
    assert len(g['geometry']) == 4 and len(g['geometry_cells']) == 96
    main[3, 1, 0, 0, 0, 2, 5, 0] += 1.
    keys, x = contrasts(main)
    assert x[keys.index(('192-dot-insertion','cal')), 3, 1, 5] == -1/32-1
    assert x[keys.index(('width-dot-insertion','cal')), 3, 1, 5] == -2/32+1
    assert x[keys.index(('width-dot-cc-identity','cal')), 3, 1, 5] == -12/32+1
    for r in tables(main, 13)['cells']:
        assert r['seed'] == 50111+r['start']
        values = main[r['start'], r['order'], WIDTHS.index(r['width']),
                      ARCHS.index(r['arch']), RECIPIENTS.index(r['recipient']),
                      INTERVENTIONS.index(r['intervention'])]
        assert r['cal'] == values[:, 0].mean() and r['ppl'] == np.exp(r['cal'])
    n = 103
    x = np.random.default_rng(12).normal(size=(88, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    documents = g.integers(docs, size=(n, docs))
    direct = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), direct, rtol=0, atol=1e-13)
    assert TAIL == .05/176
    print('Passed 88 contrast signs, reciprocal controls, cell identity, geometry and direct crossed resampling.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test for synthetic data or no arguments for verified model arrays.')
    else:
        from replay import verified
        main, dev = verified()
        assert main.shape == (6, 4, 2, 2, 2, 4, 1024, 2)
        with open('../xpiecepatch-v1/cells.csv') as f:
            reproduce(main, csv.DictReader(f))
        print('All 384 archived control cells matched.')
        for name, rows in {**tables(main), **geometry(dev)}.items():
            with open(name+'.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

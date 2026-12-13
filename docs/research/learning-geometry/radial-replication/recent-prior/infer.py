"""Paired context-range comparisons.

Axes are start, order, context, architecture, training/inference variant,
paper and metric. The first three contrasts compare each plain model
with recent plain. The remaining contrasts assess CC-C versus SS-C
under recent context, local versus recent SS-C, the recent minus full
difference in CC-C versus SS-C, and recent plain versus recent SS-C.
Positive differences indicate higher loss or log rank in the first arm.

The PCG64(50677) stream draws all (50000,6) initialization indices, all
(50000,4) order indices, then all (50000,N) paper indices as int64 in
row-major order. Each paired draw uses the Cartesian product of its lists
with multiplicity. Only the paper stage is streamed. Percentile limits
are two-sided and Bonferroni-adjusted over all twenty-eight tests.

scores.csv and cells.csv contain equal-paper metrics and exponentiated
mean losses overall and by paired cell. tests.csv gives estimates,
intervals and sign counts. contrasts.csv retains paired differences and
margins.csv records the separate start and order means. No paper identifiers
or per-paper statistics are exported.
"""
import csv
import sys
import numpy as np

CONTEXTS = ('local', 'full', 'recent', 'spread')
ARCHS = ('dot', 'radial')
VARIANTS = ('plain', 'SS-S', 'SS-C', 'CC-S', 'CC-C')
DRAWS = 50000
RNG_SEED = 50677
TAIL = .025 / 28


def validate(main):
    n = main.shape[-2]
    assert main.shape == (6, 4, 4, 2, 5, n, 5) and n > 0
    assert main.dtype == np.float64 and np.isfinite(main).all()
    raw, cal, acc, lr, mrr = np.moveaxis(main, -1, 0)
    assert np.all((lr >= 0) & (lr <= np.minimum(raw, cal) + 1e-10))
    assert np.all((acc >= 0) & (acc <= mrr + 1e-10) & (mrr <= 1))


def contrasts(main):
    validate(main)
    delta = {}
    for j, arch in enumerate(ARCHS):
        local, full, recent, spread = np.moveaxis(main[:, :, :, j], 2, 0)
        clamp = recent[:, :, 4] - recent[:, :, 2]
        effects = {
            'full-plain': full[:, :, 0] - recent[:, :, 0],
            'local-plain': local[:, :, 0] - recent[:, :, 0],
            'spread-plain': spread[:, :, 0] - recent[:, :, 0],
            'clamp': clamp,
            'local-ss': local[:, :, 2] - recent[:, :, 2],
            'interaction': clamp - (full[:, :, 4] - full[:, :, 2]),
            'plain': recent[:, :, 0] - recent[:, :, 2],
        }
        for label, d in effects.items():
            for metric, col in [('cal', 1), ('logrank', 3)]:
                delta[f'{arch}-{label}', metric] = d[..., col]
    return list(delta), np.stack(list(delta.values()))


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x document array."""
    docs = delta.shape[-1]
    assert delta.shape == (28, 6, 4, docs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(28*24, docs))
    draws = np.empty((n, 28))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, docs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 28, 24)
        draws[j:j+k] = np.einsum('btc,bc->bt', v, cell[j:j+k])/(24*docs)
    return draws


def scores(x):
    raw, cal, accuracy, logrank, mrr = x
    return dict(raw=raw, raw_ppl=np.exp(raw), cal=cal, ppl=np.exp(cal),
                accuracy=accuracy, logrank=logrank, mrr=mrr)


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
    for i, j, k in np.ndindex(4, 2, 5):
        key = dict(context=CONTEXTS[i], arch=ARCHS[j], variant=VARIANTS[k])
        values = m[:, :, i, j, k]
        means.append(dict(**key, **scores(values.mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(**key, **identity(s, o), **scores(values[s, o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins)


def self_test():
    docs = 7
    main = np.empty((6, 4, 4, 2, 5, docs, 5))
    main[...] = [6., 4., .125, 1., .25]
    expected = {}
    for j, arch in enumerate(ARCHS):
        for metric, col, scale in [('cal', 1, 1.), ('logrank', 3, -.5)]:
            k = (1-3*j)*scale/32
            offsets = k*np.array([[3, 5, 6, -4, 4], [9, 1, 2, -3, 8],
                                  [4, 2, 1, -8, 3], [7, 1, 2, 4, 6]])
            main[:, :, :, j, :, :, col] += offsets[:, :, None]
            for effect, value in [('full-plain', 5), ('local-plain', -1), ('spread-plain', 3),
                                  ('clamp', 2), ('local-ss', 5), ('interaction', -4), ('plain', 3)]:
                expected[arch+'-'+effect, metric] = k*value
    out = tables(main, 101)
    assert {k: len(v) for k, v in out.items()} == dict(
        tests=28, scores=40, cells=960, contrasts=672, margins=280)
    for row in out['tests']:
        target = expected.pop((row['contrast'], row['metric']))
        assert row['lo'] == row['estimate'] == row['hi'] == target
        key = 'positive_' if target > 0 else 'negative_'
        assert [row[key+x] for x in ('cells', 'starts', 'orders')] == [24, 6, 4]
    assert not expected
    main[3, 1, 2, 0, 2, 5, 1] += 1.
    keys, x = contrasts(main)
    assert x[keys.index(('dot-clamp', 'cal')), 3, 1, 5] == 1/16-1
    assert x[keys.index(('dot-interaction', 'cal')), 3, 1, 5] == -4/32-1
    main[3, 1, 1, 0, 2, 5, 1] += 1.
    keys, x = contrasts(main)
    assert x[keys.index(('dot-interaction', 'cal')), 3, 1, 5] == -4/32
    assert x[keys.index(('dot-plain', 'cal')), 3, 1, 5] == 3/32-1
    for r in tables(main, 13)['cells']:
        assert r['seed'] == 50111+r['start']
        values = main[r['start'], r['order'], CONTEXTS.index(r['context']),
                      ARCHS.index(r['arch']), VARIANTS.index(r['variant'])]
        assert r['cal'] == values[:, 1].mean() and r['ppl'] == np.exp(r['cal'])
    n = 103
    x = np.random.default_rng(12).normal(size=(28, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    documents = g.integers(docs, size=(n, docs))
    direct = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), direct, rtol=0, atol=1e-13)
    assert TAIL == .05/56
    print('Passed 28 contrast signs, context interaction, cell identity, five tables and direct crossed resampling.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test for synthetic data or no arguments for verified model arrays.')
    else:
        from replay import load
        main = load()
        assert main.shape == (6, 4, 4, 2, 5, 1024, 5)
        for name, rows in tables(main).items():
            with open(name+'.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

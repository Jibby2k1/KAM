"""Reciprocal first-block swaps between models with different layer-two training.

Axes are start, order, width, architecture, recipient (CC/CS), intervention
(own/donor/plus/minus), document, metric (cal/logrank). Positive insertion
means CC improved with the CS output. Positive removal means CS suffered
when given the CC output. Specificity compares CC donor with the average
of two rotated controls. Both directions of sham costs are also reported
descriptively in shams.csv. Rotations are averaged on the metric scale.

The PCG64(50577) stream draws all (50000,6) initialization indices, all
(50000,4) order indices, then all (50000,N) document indices as int64 in
row-major order. Each paired draw uses the Cartesian product of its lists
with multiplicity. Only the document stage is streamed. Percentile limits
are two-sided and Bonferroni-adjusted over all forty-eight tests.

scores.csv and cells.csv contain equal-document metrics and exponentiated
mean losses overall and by paired cell. tests.csv gives estimates,
intervals and sign counts. contrasts.csv retains paired differences and
margins.csv records the separate start and order means. No document identifiers
or per-document statistics are exported.
"""
import csv
import sys
import numpy as np

WIDTHS = (192, 384)
RECIPIENTS = ('CC', 'CS')
ARCHS = ('dot', 'radial')
INTERVENTIONS = ('own', 'donor', 'plus', 'minus')
DRAWS = 50000
RNG_SEED = 50577
TAIL = .025 / 48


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
            insertion = cc[:, :, 0] - cc[:, :, 1]
            removal = cs[:, :, 1] - cs[:, :, 0]
            by_effect = {
                'total': cc[:, :, 0] - cs[:, :, 0],
                'insertion': insertion,
                'removal': removal,
                'specificity': cc[:, :, 2:].mean(2) - cc[:, :, 1],
                'upstream': (insertion + removal)/2,
                'interaction': insertion - removal,
            }
            for label, d in by_effect.items():
                for col, metric in enumerate(('cal', 'logrank')):
                    delta[f'{width}-{arch}-{label}', metric] = d[..., col]
    return list(delta), np.stack(list(delta.values()))


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x document array."""
    docs = delta.shape[-1]
    assert delta.shape == (48, 6, 4, docs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(48*24, docs))
    draws = np.empty((n, 48))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, docs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 48, 24)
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
    means, cells, shams = [], [], []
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
        for col, metric in enumerate(('cal', 'logrank')):
            own, donor, plus, minus = a.mean((0, 1))[:, col]
            sham = (plus + minus)/2
            shams.append(dict(**key, metric=metric, plus_minus_own=plus-own,
                              minus_minus_own=minus-own, sham_minus_own=sham-own,
                              sham_minus_donor=sham-donor))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired,
                margins=margins, shams=shams)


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
                for effect, amount in [('total', 8), ('insertion', 5), ('removal', 2),
                                       ('specificity', 7), ('upstream', 3.5), ('interaction', 3)]:
                    expected[key+'-'+effect, metric] = amount*k*scale
    out = tables(main, 101)
    assert {k: len(v) for k, v in out.items()} == dict(
        tests=48, scores=32, cells=768, contrasts=1152, margins=480, shams=16)
    for row in out['tests']:
        target = expected.pop((row['contrast'], row['metric']))
        assert row['lo'] == row['estimate'] == row['hi'] == target
        key = 'positive_' if target > 0 else 'negative_'
        assert [row[key+x] for x in ('cells', 'starts', 'orders')] == [24, 6, 4]
    assert not expected
    assert out['shams'][0]['sham_minus_own'] == 2/32
    assert out['shams'][2]['sham_minus_own'] == 6/32
    assert out['shams'][2]['sham_minus_donor'] == 4/32
    main[3, 1, 0, 0, 0, 1, 5, 0] += 1.
    keys, x = contrasts(main)
    assert x[keys.index(('192-dot-insertion', 'cal')), 3, 1, 5] == 5/32-1
    assert x[keys.index(('192-dot-interaction', 'cal')), 3, 1, 5] == 3/32-1
    main[3, 1, 0, 0, 1, 1, 5, 0] += 1.
    keys, x = contrasts(main)
    assert x[keys.index(('192-dot-upstream', 'cal')), 3, 1, 5] == 3.5/32
    assert x[keys.index(('192-dot-removal', 'cal')), 3, 1, 5] == 2/32+1
    for r in tables(main, 13)['cells']:
        assert r['seed'] == 50111+r['start']
        values = main[r['start'], r['order'], WIDTHS.index(r['width']),
                      ARCHS.index(r['arch']), RECIPIENTS.index(r['recipient']),
                      INTERVENTIONS.index(r['intervention'])]
        assert r['cal'] == values[:, 0].mean() and r['ppl'] == np.exp(r['cal'])
    n = 103
    x = np.random.default_rng(12).normal(size=(48, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    documents = g.integers(docs, size=(n, docs))
    direct = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), direct, rtol=0, atol=1e-13)
    assert TAIL == .05/96
    print('Passed 48 contrast signs, reciprocal controls, cell identity, six tables and direct crossed resampling.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test for synthetic data or no arguments for verified model arrays.')
    else:
        from replay import load
        main = load()
        assert main.shape == (6, 4, 2, 2, 2, 4, 1024, 2)
        for name, rows in tables(main).items():
            with open(name+'.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

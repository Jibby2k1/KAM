"""Paired comparisons of signed training in the first and second layers.

The axes of main are start, order, width, architecture, first layer
(S/C), second layer (S/C), paper and metric. Every model uses
clamped inference. The early and late labels refer to the first and second
layers respectively. Positive values favor signed training in the
corresponding layer, averaged over the other layer. Interaction is CC - SC - CS + SS.
Positive only (CC - SC) and timing (CS - SC) favor signing only the
first layer over never signing and signing only the second layer respectively.
Each draw uses the same start index, order and paper across both widths.
Matching indices across widths does not imply identical weights.

The PCG64(50277) stream draws all (50000,6) initialization indices, all
(50000,4) order indices, then all (50000,N) paper indices as int64 in
row-major order. Each paired draw uses the Cartesian product of its lists
with multiplicity. Only the paper stage is streamed. Percentile limits
are two-sided and Bonferroni-adjusted over all forty tests.

scores.csv and cells.csv contain equal-paper metrics and exponentiated
mean losses overall and by paired cell. tests.csv gives estimates,
intervals and sign counts. contrasts.csv retains paired differences and
margins.csv records the separate start and order means. No paper identifiers
or per-paper statistics are exported.
"""
import csv
import sys
import numpy as np

RULES = ("S", "C")
WIDTHS = (192, 384)
ARCHS = ('dot', 'radial')
DRAWS = 50000
RNG_SEED = 50277
TAIL = .025 / 40


def contrasts(main):
    n = main.shape[-2]
    assert main.shape == (6, 4, 2, 2, 2, 2, n, 5) and n > 0
    assert main.dtype == np.float64 and np.isfinite(main).all()
    raw, cal, acc, lr, mrr = np.moveaxis(main, -1, 0)
    assert np.all((lr >= 0) & (lr <= np.minimum(raw, cal) + 1e-10))
    assert np.all((acc >= 0) & (acc <= mrr + 1e-10) & (mrr <= 1))
    delta = {}
    for w, i in np.ndindex(2, 2):
        width, arch = WIDTHS[w], ARCHS[i]
        ss, sc, cs, cc = (main[:, :, w, i, early, late] for early, late in np.ndindex(2, 2))
        for label, change in [
            ('early', ((cs-ss)+(cc-sc))/2),
            ('late', ((sc-ss)+(cc-cs))/2),
            ('interaction', (cc-cs)-(sc-ss)),
            ('only', cc-sc),
            ('timing', cs-sc),
        ]:
            for metric, idx in [('cal', 1), ('logrank', 3)]:
                delta[f'{width}-{arch}-{label}', metric] = change[..., idx]
    return list(delta), np.stack(list(delta.values()))


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x document array."""
    docs = delta.shape[-1]
    assert delta.shape == (40, 6, 4, docs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(40*24, docs))
    draws = np.empty((n, 40))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, docs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 40, 24)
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
    for w, i, j, k in np.ndindex(2, 2, 2, 2):
        key = dict(width=WIDTHS[w], arch=ARCHS[i], early=RULES[j], late=RULES[k])
        values = m[:, :, w, i, j, k]
        means.append(dict(**key, **scores(values.mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(**key, **identity(s, o), **scores(values[s, o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins)


def self_test():
    docs = 7
    main = np.empty((6, 4, 2, 2, 2, 2, docs, 5))
    main[...] = [6., 4., .125, 1., .25]
    expected = {}
    for w, i in np.ndindex(2, 2):
        width, arch = WIDTHS[w], ARCHS[i]
        k = (1-3*i)*(1+w/2)/32
        for metric, col, scale in [('cal', 1, 1.), ('logrank', 3, -.5)]:
            offsets = scale*k*np.array([[0, 2], [5, 12]])
            main[:, :, w, i, :, :, :, col] += offsets[:, :, None]
            for effect, value in [('early', 7.5), ('late', 4.5), ('interaction', 5),
                                  ('only', 10), ('timing', 3)]:
                expected[f'{width}-{arch}-{effect}', metric] = k*scale*value
    out = tables(main, 101)
    assert {k: len(v) for k, v in out.items()} == dict(
        tests=40, scores=16, cells=384, contrasts=960, margins=400)
    for row in out['tests']:
        target = expected.pop((row['contrast'], row['metric']))
        assert row['lo'] == row['estimate'] == row['hi'] == target
        key = 'positive_' if target > 0 else 'negative_'
        assert [row[key+x] for x in ('cells', 'starts', 'orders')] == [24, 6, 4]
    assert not expected
    main[3, 1, 0, 0, 0, 1, 5, 1] += 1.
    keys, x = contrasts(main)
    assert x[keys.index(('192-dot-early', 'cal')), 3, 1, 5] == 7.5/32-.5
    assert x[keys.index(('192-dot-late', 'cal')), 3, 1, 5] == 4.5/32+.5
    assert x[keys.index(('192-dot-interaction', 'cal')), 3, 1, 5] == 5/32-1
    assert x[keys.index(('192-dot-only', 'cal')), 3, 1, 5] == 10/32-1
    assert x[keys.index(('192-dot-timing', 'cal')), 3, 1, 5] == 3/32-1
    assert x[keys.index(('192-radial-timing', 'cal')), 3, 1, 5] == -3/16
    assert x[keys.index(('384-dot-early', 'cal')), 3, 1, 5] == 11.25/32
    assert x[keys.index(('384-radial-timing', 'cal')), 3, 1, 5] == -9/32
    for r in tables(main, 13)['cells']:
        assert r['seed'] == 50111+r['start']
        values = main[r['start'], r['order'], WIDTHS.index(r['width']), ARCHS.index(r['arch']),
                      RULES.index(r['early']), RULES.index(r['late'])]
        assert r['cal'] == values[:, 1].mean() and r['ppl'] == np.exp(r['cal'])
    n = 103
    x = np.random.default_rng(12).normal(size=(40, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    documents = g.integers(docs, size=(n, docs))
    direct = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), direct, rtol=0, atol=1e-13)
    assert TAIL == .000625
    print('Passed 40 contrast signs, layer difference, cell identity, five tables and direct crossed resampling.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test for synthetic data or no arguments for verified model arrays.')
    else:
        from replay import load
        main = load()
        assert main.shape == (6, 4, 2, 2, 2, 2, 1024, 5)
        for name, rows in tables(main).items():
            with open(name+'.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

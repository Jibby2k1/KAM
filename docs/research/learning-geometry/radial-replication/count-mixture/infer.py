"""Frozen count-mixture comparisons. See PLAN.md for scope and orientation."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError('Assertions required')

ARCHS = ('dot', 'radial')
VARIANTS = ('count', 'SS-C', 'CC-C', 'mixSS', 'mixCC')
METRICS = ('cal', 'logrank', 'accuracy', 'mrr')
DRAWS = 50000
RNG_SEED = 50777
TAIL = .025 / 42


def validate(x):
    assert x.shape == (6,4,2,5,x.shape[-2],4) and x.shape[-2] > 0
    assert x.dtype == np.float64 and np.isfinite(x).all()
    cal, lr, acc, mrr = np.moveaxis(x,-1,0)
    assert np.all((lr >= 0) & (lr <= cal + 1e-10) & (lr <= np.log(2046)+1e-10))
    assert np.all((acc >= 0) & (acc <= mrr+1e-10) & (mrr <= 1))
    assert np.all(x[:,:,:,0] == x[0,0,0,0])
    for neural, mix in [(1,3), (2,4)]:
        assert np.all(cal[:,:,:,mix] <= (cal[:,:,:,0]+cal[:,:,:,neural])/2+1e-10)


def reproduce(main, rows, count):
    assert main.shape == (6,4,2,5,1024,4)
    validate(main)
    means = main.mean(axis=-2)
    np.testing.assert_allclose(means[0,0,0,0], [float(count[m]) for m in METRICS],
                               rtol=0, atol=1e-10)
    pending = set(np.ndindex(6,4,2,2))
    for r in rows:
        if r['context'] != 'local' or int(r['budget']) != 4 or r['variant'] == 'plain':
            continue
        s, o = int(r['start']), int(r['order'])
        a, v = ARCHS.index(r['arch']), VARIANTS.index(r['variant'])
        assert int(r['seed']) == 50411+s
        pending.remove((s,o,a,v-1))
        np.testing.assert_allclose(means[s,o,a,v], [float(r[m]) for m in METRICS],
                                   atol=1e-10, rtol=0)
    assert not pending


def contrasts(main):
    validate(main)
    delta = {}
    for i, arch in enumerate(ARCHS):
        count, ss, cc, ms, mc = np.moveaxis(main[:,:,i], 2, 0)
        effects = dict(neural=cc-ss, mixed=mc-ms)
        effects.update({'count-ss': count-ms, 'count-cc': count-mc,
                        'neural-ss': ss-ms, 'neural-cc': cc-mc,
                        'interaction': (mc-ms)-(cc-ss)})
        for label, effect in effects.items():
            for col, metric in enumerate(METRICS[:3]):
                delta[arch+'-'+label,metric] = effect[...,col]*(-1 if col==2 else 1)
    return list(delta), np.stack(list(delta.values()))


def scores(x):
    return dict(zip(METRICS, x), ppl=np.exp(x[0]))


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x document array."""
    docs = delta.shape[-1]
    assert delta.shape == (42, 6, 4, docs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(42*24, docs))
    draws = np.empty((n, 42))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, docs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 42, 24)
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
    for j, k in np.ndindex(2, 5):
        key = dict(arch=ARCHS[j], variant=VARIANTS[k])
        values = m[:, :, j, k]
        means.append(dict(**key, **scores(values.mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(**key, **identity(s, o), **scores(values[s, o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, margins=margins)


def self_test():
    docs = 7
    main = np.empty((6,4,2,5,docs,4))
    main[...] = [4., 2., .25, .5]
    expected = {}
    for a, arch in enumerate(ARCHS):
        k = (a+1)/128
        offsets = k*np.array([0,6,10,-5,-3])
        main[:,:,a] += offsets[:,None,None]*np.array([1.,-.5,-1.,0.])
        for label, effect in [('neural',4), ('mixed',2), ('count-ss',5),
                              ('count-cc',3), ('neural-ss',11), ('neural-cc',13),
                              ('interaction',-2)]:
            for metric, scale in zip(METRICS,[1.,-.5,1.]):
                expected[arch+'-'+label,metric] = k*effect*scale
    out = tables(main, 101)
    assert {k:len(v) for k,v in out.items()} == dict(
        tests=42,scores=10,cells=240,contrasts=1008,margins=420)
    for row in out['tests']:
        target = expected.pop((row['contrast'],row['metric']))
        assert row['lo'] == row['estimate'] == row['hi'] == target
    assert not expected
    rows = [dict(r, context='local', budget=4) for r in out['cells']
            if r['variant'] in ('SS-C','CC-C')]
    large = np.broadcast_to(main[...,:1,:], (6,4,2,5,1024,4))
    reproduce(large, rows, out['scores'][0])
    rows[0]['cal'] += 1e-5
    try:
        reproduce(large, rows, out['scores'][0])
    except AssertionError:
        pass
    else:
        raise AssertionError('Missed baseline corruption')
    n = 103
    x = np.random.default_rng(12).normal(size=(42, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    documents = g.integers(docs, size=(n, docs))
    direct = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), direct, rtol=0, atol=1e-13)
    assert TAIL == .05/84
    print('All 42 contrast directions, direct crossed resampling and reproduction checks passed.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use no arguments or --self-test')
    else:
        from replay import load
        main = load()
        archive = Path('../xpiecefreshbudget-v1')
        count = json.loads((archive/'counts/scores.json').read_text())
        with (archive/'cells.csv').open() as f:
            reproduce(main, csv.DictReader(f), count)
        print('Reproduced archived count and 96 neural cells.')
        for name, rows in tables(main).items():
            with open(name+'.csv','w',newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

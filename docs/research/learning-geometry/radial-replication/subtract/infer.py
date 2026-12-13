"""Paired comparisons for learned suppression and signed current weights.

Scores and interventions average documents equally. Each intervention uses
the frozen signed model and its original temperature. For model contrasts
a positive estimate means signed training lowered loss or log rank.
For patch contrasts it means removing negative mass was costlier than the
specified reference (unmodified signed model or matched sham).

The PCG64(49801) stream draws all (50000,6) initialization indices, all
(50000,4) order indices, then all (50000,N) document indices as int64 in
row-major order. Each paired draw uses the Cartesian product of its lists
with multiplicity. Only the document stage is streamed. Percentile limits
are two-sided and Bonferroni-adjusted over all twenty tests. Means are in
natural units. Both model and intervention perplexities exponentiate the
mean calibrated loss, without averaging individual perplexities.

scores.csv and interventions.csv contain aggregate outcomes. cells.csv
and patch_cells.csv retain starts and orders. tests.csv contains estimates,
intervals and sign counts. contrasts.csv retains paired differences and
margins.csv records the separate start and order means. No document
identifiers or per-document statistics are exported.
"""
import csv
import sys
import numpy as np

ARCHS = ('dot', 'radial')
MODELS = tuple(prefix + arch for prefix in 'lscb' for arch in ARCHS)
DRAWS = 50000
RNG_SEED = 49801
TAIL = .025 / 20


def contrasts(main, patch):
    n = main.shape[3]
    assert main.shape == (6, 4, 8, n, 5) and n >= 1
    assert patch.shape == (6, 4, 2, 2, 2, n)
    for a in (main, patch):
        assert a.dtype == np.float64 and np.isfinite(a).all()
    raw, cal, acc, lr, mrr = np.moveaxis(main, -1, 0)
    assert np.all((lr >= 0) & (lr <= np.minimum(raw, cal) + 1e-10))
    assert np.all((acc >= 0) & (acc <= mrr + 1e-10) & (mrr <= 1))
    assert (patch >= 0).all()
    delta = {}
    for b in (0, 4, 6):
        for i, arch in enumerate(ARCHS):
            label = MODELS[b+i] + '-' + MODELS[2+i]
            for name, arr in [('cal', cal), ('logrank', lr)]:
                delta[label, name] = arr[:, :, b+i] - arr[:, :, 2+i]
    for i, arch in enumerate(ARCHS):
        for layer in range(2):
            clamp, sham = np.moveaxis(patch[:, :, i, layer], 2, 0)
            label = f'{arch}-L{layer+1}-clamp-'
            delta[label+'signed', 'cal'] = clamp - cal[:, :, 2+i]
            delta[label+'sham', 'cal'] = clamp - sham
    return list(delta), np.stack(list(delta.values()))


def resample(delta, n=DRAWS, chunk=512):
    """Return draw x test, avoiding a draw x test x cell x document array."""
    docs = delta.shape[-1]
    assert delta.shape == (20, 6, 4, docs)
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))

    def weights(num, k):
        ix = rng.integers(k, size=(num, k), dtype=np.int64)
        ix += np.arange(num)[:, None] * k
        return np.bincount(ix.ravel(), minlength=num*k).reshape(num, k)

    s = weights(n, 6)
    o = weights(n, 4)
    cell = (s[:, :, None]*o[:, None, :]).reshape(n, 24)
    flat = np.ascontiguousarray(delta.reshape(20*24, docs))
    draws = np.empty((n, 20))
    for j in range(0, n, chunk):
        k = min(n-j, chunk)
        counts = weights(k, docs).astype(np.float64)
        v = (counts @ flat.T).reshape(k, 20, 24)
        draws[j:j+k] = np.einsum('btc,bc->bt', v, cell[j:j+k])/(24*docs)
    return draws


def scores(x):
    raw, cal, accuracy, logrank, mrr = x
    return dict(raw=raw, raw_ppl=np.exp(raw), cal=cal, ppl=np.exp(cal),
                accuracy=accuracy, logrank=logrank, mrr=mrr)


def identity(s, o):
    return dict(start=s, seed=49811+s, order=o)


def tables(main, patch, n=DRAWS):
    keys, delta = contrasts(main, patch)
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
    means, cells, interventions, pcells = [], [], [], []
    m = main.mean(3)
    for i, model in enumerate(MODELS):
        means.append(dict(arch=model, **scores(m[:, :, i].mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(arch=model, **identity(s, o), **scores(m[s, o, i])))
    p = patch.mean(-1)
    for i, layer, c in np.ndindex(2, 2, 2):
        key = dict(arch=ARCHS[i], layer=layer+1, patch=('clamp', 'sham')[c])
        value = p[:, :, i, layer, c]
        change = value-m[:, :, 2+i, 1]
        interventions.append(dict(**key, cal=value.mean(), ppl=np.exp(value.mean()),
                                  change=change.mean()))
        for s, o in np.ndindex(6, 4):
            pcells.append(dict(**key, **identity(s, o), cal=value[s, o],
                               ppl=np.exp(value[s, o]), change=change[s, o]))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired,
                margins=margins, interventions=interventions, patch_cells=pcells)


def self_test():
    docs = 7
    main = np.empty((6, 4, 8, docs, 5))
    main[...] = [6., 4., .125, 1., .25]
    offsets = np.arange(8)/16
    main[..., 1] += offsets[:, None]
    main[..., 3] += offsets[:, None]/2
    patch = np.empty((6, 4, 2, 2, 2, docs))
    for i, l, c in np.ndindex(2, 2, 2):
        patch[:, :, i, l, c] = 4. + offsets[2+i] + (1+2*i+l-c)/8
    out = tables(main, patch, 101)
    assert {k: len(v) for k, v in out.items()} == dict(
        tests=20, scores=8, cells=192, contrasts=480, margins=200,
        interventions=8, patch_cells=192)
    for row in out['tests']:
        label = row['contrast']
        if '-clamp-' in label:
            arch, layer, _, ref = label.split('-')
            expected = (1 if ref == 'sham' else 2*ARCHS.index(arch)+int(layer[1]))/8
        else:
            a, b = label.split('-')
            expected = (offsets[MODELS.index(a)]-offsets[MODELS.index(b)])
            expected *= (1. if row['metric'] == 'cal' else .5)
        assert row['lo'] == row['estimate'] == row['hi'] == expected
        key = 'positive_' if expected > 0 else 'negative_'
        assert [row[key+x] for x in ('cells', 'starts', 'orders')] == [24, 6, 4]
    main[3, 1, 2, 5, 1] += 1.
    keys, x = contrasts(main, patch)
    assert x[keys.index(('ldot-sdot', 'cal')), 3, 1, 5] == -1.125
    assert x[keys.index(('dot-L1-clamp-signed', 'cal')), 3, 1, 5] == -.875
    assert x[keys.index(('dot-L1-clamp-sham', 'cal')), 3, 1, 5] == .125
    n = 103
    x = np.random.default_rng(12).normal(size=(20, 6, 4, docs))
    g = np.random.default_rng(RNG_SEED)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    documents = g.integers(docs, size=(n, docs))
    direct = np.stack([x[:, s[:, None, None], o[None, :, None], d].mean((1, 2, 3))
                       for s, o, d in zip(starts, orders, documents)])
    for k in [1, 13, n]:
        np.testing.assert_allclose(resample(x, n, k), direct, rtol=0, atol=1e-13)
    assert TAIL == .00125
    print('Passed 20 contrast signs, patch reference, cell identity, seven tables and direct crossed resampling.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test for synthetic data or no arguments for verified model arrays.')
    else:
        from replay import load
        for name, rows in tables(*load()).items():
            with open(name+'.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

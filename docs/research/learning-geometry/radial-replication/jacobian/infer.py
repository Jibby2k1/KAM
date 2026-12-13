"""Training forward and local derivative contrasts under two inference rules.

Each document contributes equally. S denotes signed and C clamped.
Within each scoring and inference rule the forward effect averages
C minus S over derivative choices. The backward effect averages C minus S
over training forward choices. The interaction is (CC-CS)-(SC-SS), first
letter forward. Advantage is CC minus SS. Each model uses a development
temperature fitted for the corresponding inference rule. Patches always
use SS weights and the original intact temperature. Both minus intact and
both minus layer 1 minus layer 2 plus intact are the two frozen contrasts.
The sham is descriptive. All tests use calibrated loss in nats per token.

The PCG64(49931) stream draws all (50000,6) initialization indices, all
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
RULES = ('S', 'C')
PATCHES = ('intact', 'layer1', 'layer2', 'both', 'sham')
DRAWS = 50000
RNG_SEED = 49931
TAIL = .025 / 20


def contrasts(main, patch):
    n = main.shape[-2]
    assert main.shape == (6, 4, 2, 2, 2, 2, n, 3) and n >= 1
    assert patch.shape == (6, 4, 2, 5, n)
    for a in (main, patch):
        assert a.dtype == np.float64 and np.isfinite(a).all()
    cal, lr, acc = np.moveaxis(main, -1, 0)
    assert np.all((lr >= 0) & (lr <= cal + 1e-10))
    assert np.all((acc >= 0) & (acc <= 1))
    assert (patch >= 0).all()
    delta = {}
    for i, arch in enumerate(ARCHS):
        for j, mode in enumerate(RULES):
            ss, sc, cs, cc = (cal[:, :, i, f, b, j] for f, b in np.ndindex(2, 2))
            label = f'{arch}-{mode}-'
            delta[label+'forward', 'cal'] = ((cs-ss)+(cc-sc))/2
            delta[label+'backward', 'cal'] = ((sc-ss)+(cc-cs))/2
            delta[label+'interaction', 'cal'] = (cc-cs)-(sc-ss)
            delta[label+'advantage', 'cal'] = cc-ss
    for i, arch in enumerate(ARCHS):
        intact, first, second, both, _ = np.moveaxis(patch[:, :, i], 2, 0)
        delta[arch+'-both-intact', 'cal'] = both-intact
        delta[arch+'-both-interaction', 'cal'] = (both-first)-(second-intact)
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
    cal, logrank, accuracy = x
    return dict(cal=cal, ppl=np.exp(cal), accuracy=accuracy, logrank=logrank)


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
    m = main.mean(-2)
    for i, f, b, j in np.ndindex(2, 2, 2, 2):
        key = dict(arch=ARCHS[i], forward=RULES[f], backward=RULES[b], inference=RULES[j])
        values = m[:, :, i, f, b, j]
        means.append(dict(**key, **scores(values.mean((0, 1)))))
        for s, o in np.ndindex(6, 4):
            cells.append(dict(**key, **identity(s, o), **scores(values[s, o])))
    p = patch.mean(-1)
    for i, c in np.ndindex(2, 5):
        key = dict(arch=ARCHS[i], patch=PATCHES[c])
        value = p[:, :, i, c]
        change = value-p[:, :, i, 0]
        interventions.append(dict(**key, cal=value.mean(), ppl=np.exp(value.mean()),
                                  change=change.mean()))
        for s, o in np.ndindex(6, 4):
            pcells.append(dict(**key, **identity(s, o), cal=value[s, o],
                               ppl=np.exp(value[s, o]), change=change[s, o]))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired,
                margins=margins, interventions=interventions, patch_cells=pcells)


def self_test():
    docs = 7
    main = np.empty((6, 4, 2, 2, 2, 2, docs, 3))
    main[...] = [4., 1., .125]
    patch = np.empty((6, 4, 2, 5, docs))
    expected = {}
    for i, a in enumerate(ARCHS):
        for j, mode in enumerate(RULES):
            k = (i+1)*(-1 if j else 1)/16
            # SS, SC, CS, CC have offsets 0, -2, 3, 5.
            main[:, :, i, :, :, j, :, 0] += k*np.array([[0, -2], [3, 5]])[..., None]
            for name, effect in zip(('forward','backward','interaction','advantage'), (5,0,4,5)):
                expected[f'{a}-{mode}-{name}'] = effect*k
        d = (i+1)/16
        patch[:, :, i] = 4. + d*np.array([0, 2, 4, 3, 99])[:, None]
        expected[a+'-both-intact'] = 3*d
        expected[a+'-both-interaction'] = -3*d
    out = tables(main, patch, 101)
    assert {k: len(v) for k, v in out.items()} == dict(
        tests=20, scores=16, cells=384, contrasts=480, margins=200,
        interventions=10, patch_cells=240)
    for row in out['tests']:
        target = expected[row['contrast']]
        assert row['lo'] == row['estimate'] == row['hi'] == target
        for key, sign in [('positive_', 1), ('negative_', -1)]:
            counts = [24, 6, 4] if target*sign > 0 else [0, 0, 0]
            assert [row[key+x] for x in ('cells', 'starts', 'orders')] == counts
    main[3, 1, 1, 0, 1, 0, 5, 0] += 1.
    keys, x = contrasts(main, patch)
    for effect, change in zip(('forward','backward','interaction','advantage'), (-.5,.5,-1.,0.)):
        label = 'radial-S-'+effect
        assert x[keys.index((label,'cal')), 3, 1, 5] == expected[label]+change
    assert x[keys.index(('radial-both-interaction','cal')),3,1,5] == -.375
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
        main, patch = load()
        assert main.shape[-2] == 1024
        for name, rows in tables(main, patch).items():
            with open(name+'.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

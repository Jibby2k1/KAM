"""Signed residual comparison. Positive values favor the full residual.

The bootstrap resamples initializations and orders independently on fixed texts.
Inputs are mean metrics over all target positions within each document.
"""
import csv
import sys
import numpy as np

MODELS = ('dot', 'radial', 'ldot', 'lradial', 'gdot', 'gradial', 'sdot', 'sradial')
PANELS = ('grants', 'meetings')
METRICS = ('cal', 'logrank')
CONTRASTS = ('ldot-gdot', 'ldot-gradial', 'sdot-gdot', 'sradial-gradial')
SHAPE = (6, 4, 8, 1557, 5)


def aggregate(v):
    """Return panel x model x initialization x order x metric."""
    assert v.shape == SHAPE and v.dtype == np.float64 and np.isfinite(v).all()
    raw, cal, acc, lr, mrr = np.moveaxis(v, -1, 0)
    assert np.all((lr >= 0) & (lr <= np.minimum(raw, cal) + 1e-10))
    assert np.all((acc >= 0) & (acc <= mrr + 1e-10) & (mrr <= 1))
    g, s, l = (a.mean(axis=3) for a in np.split(v, [1024, 1281], axis=3))
    return np.stack((g, (s+l)/2)).transpose(0, 3, 1, 2, 4)


def scores(x):
    raw, cal, accuracy, logrank, mrr = x
    return dict(raw=raw, raw_ppl=np.exp(raw), cal=cal, ppl=np.exp(cal),
                accuracy=accuracy, logrank=logrank, mrr=mrr)


def differences(p):
    """Keep the same cell for each subtraction."""
    x = np.moveaxis(p[..., [1, 3]], -1, 2)
    pairs = [tuple(MODELS.index(m) for m in contrast.split('-')) for contrast in CONTRASTS]
    return np.stack([x[:, i] - x[:, j] for i, j in pairs])


def intervals(delta, n=200000):
    """Shared crossed draws, Bonferroni-adjusted over sixteen intervals."""
    assert delta.shape == (4, 2, 2, 6, 4)
    rng = np.random.Generator(np.random.PCG64(49443))

    def weights(k):
        draws = rng.integers(0, k, size=(n, k)) + np.arange(n)[:, None]*k
        return np.bincount(draws.ravel(), minlength=n*k).reshape(n, k)

    s = weights(6)
    o = weights(4)
    draws = np.einsum('ni,cpmij,nj->ncpm', s, delta, o)/24
    return np.quantile(draws, [.025/16, 1-.025/16], axis=0)


def decision(x, lo, hi):
    assert x.shape == (2, 2, 6, 4) and lo.shape == hi.shape == (2, 2)
    starts, orders = x.mean(-1), x.mean(-2)
    npos = (starts > 0).all((0, 1)).sum()
    nneg = (starts < 0).all((0, 1)).sum()
    joint = 'unresolved'
    if (lo > 0).all() and (orders > 0).all() and npos >= 5:
        joint = 'win'
    elif (hi < 0).all() and (orders < 0).all() and nneg >= 5:
        joint = 'loss'
    return dict(common_positive_starts=npos, common_negative_starts=nneg, joint=joint)


def signs(x):
    starts, orders = x.mean(1), x.mean(0)
    return dict(positive_starts=(starts > 0).sum(), negative_starts=(starts < 0).sum(),
                positive_orders=(orders > 0).sum(), negative_orders=(orders < 0).sum(),
                positive_cells=(x > 0).sum(), negative_cells=(x < 0).sum())


def tables(v, n=200000):
    p = aggregate(v)
    delta = differences(p)
    lo, hi = intervals(delta, n)
    tests, paired, cells, means = [], [], [], []
    for j, contrast in enumerate(CONTRASTS):
        gate = decision(delta[j], lo[j], hi[j])
        for h, panel in enumerate(PANELS):
            for m, metric in enumerate(METRICS):
                key = dict(panel=panel, contrast=contrast, metric=metric)
                x = delta[j, h, m]
                tests.append(dict(**key, estimate=x.mean(), lo=lo[j, h, m],
                                  hi=hi[j, h, m], **signs(x), **gate))
                for s, o in np.ndindex(6, 4):
                    paired.append(dict(**key, seed=49201+s, order=o, estimate=x[s, o]))
    for h, panel in enumerate(PANELS):
        for a, arch in enumerate(MODELS):
            key = dict(panel=panel, arch=arch)
            z = p[h, a]
            means.append(dict(**key, **scores(z.mean((0, 1)))))
            for s, o in np.ndindex(6, 4):
                cells.append(dict(**key, seed=49201+s, order=o, **scores(z[s, o])))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired)


def self_test():
    base = np.empty((1, 1, *SHAPE[2:]))
    base[...] = [6., 4., .125, 1., .25]
    base[..., 1024:1281, 1] += .25
    base[..., 1281:, 1] += .75
    for i, shift in enumerate([0., 0., 0., 0., -.25, -.5, .25, .5]):
        base[0, 0, i, :, 1] += shift
        base[0, 0, i, :, 3] += shift/2
    v = np.broadcast_to(base, SHAPE)
    out = tables(v, 101)
    assert {k: len(t) for k, t in out.items()} == dict(tests=16, scores=16, cells=384, contrasts=384)
    for r in out['tests']:
        expect = [.25, .5, .5, 1.][CONTRASTS.index(r['contrast'])]
        expect *= (1. if r['metric'] == 'cal' else .5)
        assert r['joint'] == 'win' and (r['lo'], r['estimate'], r['hi']) == (expect,)*3
    for r in out['scores']:
        if r['arch'] == 'ldot':
            x = 4. if r['panel'] == 'grants' else 4.5
            assert r['cal'] == x and r['ppl'] == np.exp(x)
    p = aggregate(v)
    p[0, 4, 4, 2, 3] += 1.
    d = differences(p)
    assert d[0, 0, 1, 4, 2] == -.875 and (d < 0).sum() == 2
    # A single bad start is allowed. Two different bad starts or one bad order fail.
    x = np.ones((2, 2, 6, 4))
    b = np.ones((2, 2))*.01
    x[0, 0, 0] = -1.
    assert decision(x, b, b)['joint'] == 'win'
    assert decision(-x, -b, -b)['joint'] == 'loss'
    assert decision(x, b*0, b)['joint'] == 'unresolved'
    x[1, 1, 1] = -1.
    assert decision(x, b, b)['joint'] == 'unresolved'
    x[:] = 1.
    x[0, 0, :, 0] = -1.
    assert decision(x, b, b)['joint'] == 'unresolved'
    n = 1001
    delta = np.random.default_rng(42).normal(size=(4, 2, 2, 6, 4))
    g = np.random.default_rng(49443)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    draws = np.stack([delta[..., s[:, None], o].mean((-2, -1)) for s, o in zip(starts, orders)])
    np.testing.assert_allclose(intervals(delta, n), np.quantile(draws, [.025/16, 1-.025/16], axis=0),
                               atol=1e-13, rtol=0)
    print('Passed city weights, four paired contrasts, seeds, signs, gates and 16-interval correction.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif sys.argv[1:]:
        raise SystemExit('Use --self-test for synthetic fixtures or no arguments after collection.')
    else:
        from replay import load
        for name, rows in tables(load()).items():
            with open(name+'.csv', 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

"""Final-checkpoint context comparison, all differences in natural units.

Gaps are dot minus radial. Costs are condition minus full within architecture.
Only standalone tests carry inference. Blend changes apply to the candidate alone.
Use --self-test for synthetic inputs without importing replay or accessing files.
"""
import csv
import sys
import numpy as np

PREDICTORS = ('standalone', 'blend')
PANELS = ('grants', 'meetings')
CONDITIONS = ('full', 'local', 'cut', 'recal')
ARCHS = ('dot', 'radial')
METRICS = ('cal', 'logrank')
CONTRASTS = ('local', 'interaction')
SHAPE = (2, 4, 2, 6, 4, 1557, 5)


def aggregate(v):
    assert v.shape == SHAPE and np.isfinite(v).all()
    # Both cuts use the same standalone logits. Temperature preserves ordering.
    np.testing.assert_allclose(v[0, 2, ..., [0, 2, 3, 4]],
                               v[0, 3, ..., [0, 2, 3, 4]], rtol=0, atol=1e-10)
    np.testing.assert_allclose(v[1, ..., 0], v[1, ..., 1], rtol=0, atol=1e-10)
    raw, cal, accuracy, logrank, mrr = np.moveaxis(v, -1, 0)
    assert (accuracy >= 0).all() and (accuracy <= mrr+1e-10).all() and (mrr <= 1+1e-10).all()
    assert (logrank >= 0).all() and (np.minimum(raw, cal) >= logrank-1e-10).all()
    g, s, l = (x.mean(axis=-2, dtype=np.float64)
               for x in np.split(v, [1024, 1281], axis=-2))
    return np.stack((g, (s+l)/2), axis=1)


def scores(x, standalone):
    raw, cal, accuracy, logrank, mrr = x
    return dict(raw=raw if standalone else '', raw_ppl=np.exp(raw) if standalone else '',
                cal=cal, ppl=np.exp(cal), accuracy=accuracy, logrank=logrank, mrr=mrr)


def signs(x):
    starts, orders = x.mean(1), x.mean(0)
    return dict(positive_starts=(starts > 0).sum(), negative_starts=(starts < 0).sum(),
                positive_orders=(orders > 0).sum(), negative_orders=(orders < 0).sum(),
                positive_cells=(x > 0).sum(), negative_cells=(x < 0).sum())


def describe(p):
    means, cells, gaps, costs = [], [], [], []
    for i, predictor in enumerate(PREDICTORS):
        for h, panel in enumerate(PANELS):
            for j, condition in enumerate(CONDITIONS):
                key = dict(predictor=predictor, panel=panel, condition=condition)
                d, r = p[i, h, j]
                for a, arch in enumerate(ARCHS):
                    z = p[i, h, j, a]
                    means.append(dict(**key, arch=arch, **scores(z.mean((0, 1)), i == 0)))
                    for s, o in np.ndindex(6, 4):
                        cells.append(dict(**key, arch=arch, seed=49201+s, order=o,
                                          **scores(z[s, o], i == 0)))
                    for metric, k in zip(METRICS, (1, 3)):
                        change = z[..., k] - p[i, h, 0, a, ..., k]
                        costs.append(dict(**key, arch=arch, metric=metric, change=change.mean()))
                for metric, k in zip(METRICS, (1, 3)):
                    x = d[..., k] - r[..., k]
                    gaps.append(dict(**key, metric=metric, estimate=x.mean(), **signs(x)))
    return dict(scores=means, cells=cells, gaps=gaps, costs=costs)


def differences(p):
    # predictors, panels, conditions, metrics, starts, orders
    gap = np.moveaxis(np.take(p[:, :, :, 0]-p[:, :, :, 1], [1, 3], axis=-1), -1, 3)
    full, local = gap[:, :, 0], gap[:, :, 1]
    return np.stack((local, full-local), axis=1)


def intervals(delta, n=200000):
    """One grid per draw, shared across both contrasts, panels and metrics."""
    assert delta.shape == (2, 2, 2, 6, 4)
    rng = np.random.Generator(np.random.PCG64(49443))

    def weights(k):
        draws = rng.integers(0, k, size=(n, k)) + np.arange(n)[:, None]*k
        return np.bincount(draws.ravel(), minlength=n*k).reshape(n, k)

    s = weights(6)
    o = weights(4)
    draws = np.einsum('ni,cpmij,nj->ncpm', s, delta, o)/24
    return np.quantile(draws, [.025/8, 1-.025/8], axis=0)


def decision(x, lo, hi):
    """Joint gate for one contrast over two panels and two metrics."""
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


def infer(delta, n=200000):
    lo, hi = intervals(delta[0], n)
    tests, blend, paired = [], [], []
    for j, contrast in enumerate(CONTRASTS):
        gate = decision(delta[0, j], lo[j], hi[j])
        for h, panel in enumerate(PANELS):
            for m, metric in enumerate(METRICS):
                key = dict(panel=panel, contrast=contrast, metric=metric)
                for i, predictor in enumerate(PREDICTORS):
                    x = delta[i, j, h, m]
                    if i == 0:
                        tests.append(dict(**key, estimate=x.mean(), lo=lo[j, h, m], hi=hi[j, h, m],
                                          **signs(x), **gate))
                    else:
                        blend.append(dict(**key, estimate=x.mean(), **signs(x)))
                    for s, o in np.ndindex(6, 4):
                        paired.append(dict(predictor=predictor, **key, seed=49201+s,
                                           order=o, saving=x[s, o]))
    return dict(tests=tests, blend=blend, contrasts=paired)


def tables(v, n=200000):
    p = aggregate(v)
    return {**describe(p), **infer(differences(p), n)}


def self_test():
    rng = np.random.default_rng(194)
    # Distinct values across geographic splits, with different blend and standalone gaps.
    base = np.empty((2, 4, 2, 1, 1, 1557, 5))
    base[...] = [5., 4., .1, 2., .2]
    base[..., 1024:1281, 1] += .2
    base[..., 1281:, 1] += .8
    for i, j in np.ndindex(2, 2):
        base[i, j, 0, ..., 1] += (.125, .0625)[j]*(1-2*i)
        base[i, j, 0, ..., 3] += (.125, .0625)[j]*(1-2*i)
    base[1, ..., 0] = base[1, ..., 1]
    v = np.broadcast_to(base, SHAPE)
    p = aggregate(v)
    np.testing.assert_allclose(p[0, 1, 0, 1, :, :, 1], 4.5)
    np.testing.assert_allclose(differences(p)[0], .0625)
    np.testing.assert_allclose(differences(p)[1], -.0625)
    out = tables(v, 101)
    assert {k: len(v) for k, v in out.items()} == dict(scores=32, cells=768, gaps=32, costs=64,
                                                       tests=8, blend=8, contrasts=384)
    assert all(r['joint'] == 'win' for r in out['tests'])
    assert all(r['estimate'] < 0 and 'joint' not in r for r in out['blend'])
    for row in out['cells']+out['scores']:
        assert (row['raw'] == '' and row['raw_ppl'] == '') == (row['predictor']=='blend')
        np.testing.assert_allclose(row['ppl'], np.exp(row['cal']))
    x = np.ones((2, 2, 6, 4))
    b = np.ones((2, 2))*.01
    x[0, 0, 0] = -1.
    assert decision(x, b, b)['joint'] == 'win'
    assert decision(-x, -b, -b)['joint'] == 'loss'
    assert decision(x, b*0, b)['joint'] == 'unresolved'
    x[1, 1, 1] = -1.
    assert decision(x, b, b)['joint'] == 'unresolved'
    assert decision(-x, -b, -b)['joint'] == 'unresolved'
    x[:] = 1.
    x[0, 0, :, 0] = 0.
    assert decision(x, b, b)['joint'] == 'unresolved'
    n = 1001
    delta = rng.normal(size=(2, 2, 2, 6, 4))
    g = np.random.default_rng(49443)
    starts = g.integers(6, size=(n, 6))
    orders = g.integers(4, size=(n, 4))
    draws = np.stack([delta[..., s[:, None], o].mean((-2, -1)) for s, o in zip(starts, orders)])
    np.testing.assert_allclose(intervals(delta, n), np.quantile(draws, [.025/8, 1-.025/8], axis=0),
                               atol=1e-13, rtol=0)
    print('Verified paired draws, equal-city weighting, both directional gates, contrasts and seven schemas.')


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

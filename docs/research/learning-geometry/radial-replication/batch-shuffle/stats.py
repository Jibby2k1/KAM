"""Paired shuffle experiment. Run with --self-test for synthetic fixtures only.

Raw shifts are intervention minus identity in natural units. The gap is
dot minus radial. Positive squared contrasts favor greater early sensitivity.
"""
import csv
import sys
import numpy as np

PANELS = ('grants', 'meetings')
METRICS = ('cal', 'logrank')
SEEDS = tuple(range(49201, 49207))
STEPS = (0, 32, 128, 512, 1024, 1536, 2048)
LABELS = ('raw cal accuracy logrank mrr topchange rankchange slack offset '
          'rare rare_cal rare_rank common_cal common_rank competition tail').split()


def save(name, rows):
    with open(name + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(v):
    """Preserve starts and orders, giving Seattle and Long Beach equal weight."""
    assert v.shape == (3, 2, 6, 4, 7, 1557, 16)
    p = np.empty((2, 3, 2, 6, 4, 7, 16))
    for j, arm in enumerate(v):
        assert np.isfinite(arm).all()
        for total, a, b in [(1, 3, 7), (0, 1, 8), (1, 10, 12), (3, 11, 13), (7, 14, 15)]:
            np.testing.assert_allclose(arm[..., total], arm[..., a]+arm[..., b],
                                       atol=1e-11, rtol=0)
        g, s, l = [x.mean(axis=-2, dtype=np.float64)
                   for x in np.split(arm, [1024, 1281], axis=-2)]
        p[0, j] = g
        p[1, j] = (s + l)/2
    np.testing.assert_array_equal(p[:, 1, ..., :3, :], p[:, 0, ..., :3, :])
    np.testing.assert_array_equal(p[:, 2, ..., :4, :], p[:, 0, ..., :4, :])
    return p


def scores(x):
    return dict(**dict(zip(LABELS, x)), ppl=np.exp(x[1]), raw_ppl=np.exp(x[0]))


def shifts(base, alt):
    """Accept two arrays shaped (architecture, start, order), or a single pair."""
    control = base[0] - base[1]
    gap = alt[0] - alt[1]
    dot, radial = alt - base
    delta = gap - control
    cancellation = -2 * dot * radial
    np.testing.assert_allclose(delta**2, dot**2 + radial**2 + cancellation,
                               atol=1e-13, rtol=1e-11)
    out = dict(control=np.mean(control), gap=np.mean(gap))
    for label, values in [('dot', dot), ('radial', radial), ('gap', delta)]:
        ms = np.mean(values**2)
        out[label+'_shift'] = np.mean(values)
        out[label+'_abs'] = np.mean(np.abs(values))
        out[label+'_ms'] = ms
        out[label+'_rms'] = np.sqrt(ms)
    out['gap_rms_milli'] = 1000 * out['gap_rms']
    out['cancellation'] = np.mean(cancellation)
    return out


def describe(p):
    sizes, cells, means, paired = [], [], [], []
    for panel, panel_scores in zip(PANELS, p):
        for k, step in enumerate(STEPS):
            control = panel_scores[0, :, :, :, k]
            for arm, alt in zip('IEL', panel_scores[:, :, :, :, k]):
                key = dict(panel=panel, step=step, arm=arm)
                for arch, a in zip(('dot', 'radial'), alt):
                    sizes.append(dict(**key, arch=arch, **scores(a.mean((0, 1)))))
                    for i, seed in enumerate(SEEDS):
                        for j in range(4):
                            cells.append(dict(**key, arch=arch, seed=seed, order=j,
                                              **scores(a[i, j])))
                if arm == 'I':
                    continue
                for metric in METRICS:
                    col = LABELS.index(metric)
                    a, b = control[..., col], alt[..., col]
                    means.append(dict(**key, metric=metric, **shifts(a, b)))
                    for i, seed in enumerate(SEEDS):
                        for j in range(4):
                            paired.append(dict(**key, metric=metric, seed=seed, order=j,
                                               **shifts(a[:, i, j], b[:, i, j])))
    save('scores', sizes)
    save('cells', cells)
    save('shifts', means)
    save('paired', paired)


def intervals(x, n=200000):
    """One shared six-by-four resampled grid for all contrasts per draw."""
    assert x.shape == (2, 2, 6, 4)
    rng = np.random.Generator(np.random.PCG64(49303))

    def weights(k):
        z = rng.integers(k, size=(n, k)) + np.arange(n)[:, None]*k
        return np.bincount(z.ravel(), minlength=n*k).reshape(n, k)

    sw = weights(6)
    ow = weights(4)
    values = np.einsum('ni,pmij,nj->npm', sw, x, ow)/24
    return np.quantile(values, [.025/4, 1 - .025/4], axis=0)


def decision(x, lo, hi):
    common_pos = (x.mean(-1) > 0).all((0, 1)).sum()
    common_neg = (x.mean(-1) < 0).all((0, 1)).sum()
    order = x.mean(-2)
    joint = 'unresolved'
    if common_pos >= 5 and (order > 0).all() and (lo > 0).all():
        joint = 'early'
    elif common_neg >= 5 and (order < 0).all() and (hi < 0).all():
        joint = 'late'
    return dict(common_positive_starts=common_pos, common_negative_starts=common_neg,
                joint=joint)


def infer(p):
    # Eliminate the decoder axis, then retain only final calibrated loss and log rank.
    d = p[:, :, 0, :, :, -1] - p[:, :, 1, :, :, -1]
    g = np.moveaxis(d[..., [1, 3]], -1, 2)
    early = (g[:, 1] - g[:, 0])**2
    late = (g[:, 2] - g[:, 0])**2
    x = early - late
    lo, hi = intervals(x)
    verdict = decision(x, lo, hi)
    tests, contrasts = [], []
    for h, panel in enumerate(PANELS):
        for m, metric in enumerate(METRICS):
            a = x[h, m]
            starts, orders = a.mean(1), a.mean(0)
            key = dict(panel=panel, metric=metric)
            tests.append(dict(**key, estimate=a.mean(), lo=lo[h, m], hi=hi[h, m],
                              early_rms_milli=1000*np.sqrt(early[h, m].mean()),
                              late_rms_milli=1000*np.sqrt(late[h, m].mean()),
                              positive_starts=(starts > 0).sum(), negative_starts=(starts < 0).sum(),
                              positive_orders=(orders > 0).sum(), negative_orders=(orders < 0).sum(),
                              positive_cells=(a > 0).sum(), negative_cells=(a < 0).sum(), **verdict))
            for i, seed in enumerate(SEEDS):
                for j in range(4):
                    contrasts.append(dict(**key, seed=seed, order=j, early_sq=early[h, m, i, j],
                                          late_sq=late[h, m, i, j], contrast=a[i, j]))
    save('tests', tests)
    save('contrasts', contrasts)


def self_test():
    import tempfile
    import os
    rng = np.random.default_rng(49303)
    x = np.arange(96, dtype=float).reshape(2, 2, 6, 4)/13
    s = rng.integers(6, size=(1001, 6))
    o = rng.integers(4, size=(1001, 4))
    expanded = x[:, :, s[:, :, None], o[:, None, :]].mean((-1, -2))
    np.testing.assert_allclose(intervals(x, 1001),
                               np.quantile(expanded, [.00625, .99375], axis=2), atol=1e-13)
    a = np.ones((2, 2, 6, 4))
    bound = np.ones((2, 2))
    a[0, 0, 0] = -.1
    assert decision(a, bound, bound)['joint'] == 'early'
    assert decision(-a, -bound, -bound)['joint'] == 'late'
    assert decision(a, bound*0, bound)['joint'] == 'unresolved'
    a[1, 1, 1] = -.1
    assert decision(a, bound, bound)['joint'] == 'unresolved'
    a[:] = 1
    a[..., 0] = -.1
    assert decision(a, bound, bound)['joint'] == 'unresolved'
    q = shifts(np.zeros((2, 6, 4)), np.full((2, 6, 4), 3.))
    assert q['gap_ms'] == 0 and q['cancellation'] == -18
    u = np.zeros((1557, 16))
    u[:1024, 2], u[1024:1281, 2], u[1281:, 2] = .5, .25, .5
    p = aggregate(np.broadcast_to(u, (3, 2, 6, 4, 7, 1557, 16)))
    np.testing.assert_array_equal(p[0, ..., 2], .5)
    np.testing.assert_array_equal(p[1, ..., 2], .375)
    for k in [1, 3]:
        p[:, 1, 0, :, :, -1, k] = .003
        p[:, 1, 1, :, :, -1, k] = .001
        p[:, 2, 0, :, :, -1, k] = .001
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            describe(p)
            infer(p)
            for name, n in [('cells', 2016), ('scores', 84), ('paired', 1344),
                            ('shifts', 56), ('contrasts', 96), ('tests', 4)]:
                with open(name+'.csv') as f:
                    rows = list(csv.DictReader(f))
                assert len(rows) == n
            for row in rows:
                assert row['joint'] == 'early'
                np.testing.assert_allclose([float(row[k]) for k in
                                            ('estimate', 'early_rms_milli', 'late_rms_milli')],
                                           [3e-6, 2, 1])
        finally:
            os.chdir(cwd)
    print('Synthetic grid indexing, joint gates, cancellation, panel weights and CSVs verified.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif len(sys.argv) == 1:
        from replay import load
        panels = aggregate(load())
        describe(panels)
        infer(panels)
    else:
        raise SystemExit('Expected no arguments or --self-test')

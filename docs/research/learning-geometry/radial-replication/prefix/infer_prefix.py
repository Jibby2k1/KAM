"""Registered final-update prefix tests. Loss and log rank are in natural units.

The pooled swap averages the two donors' scores. It does not average predictions.
Positive mean = replacing the prefix hurt the average full decoder.
Positive interaction = replacing the prefix hurt radial more than dot.
"""
import csv
import sys

import numpy as np

from stats import intervals, decision, signs

MODELS = ('dot', 'radial', 'ldot', 'lradial')
CONDITIONS = ('original', 'swap1', 'swap2', 'pooled')
PANELS = ('grants', 'meetings')
METRICS = ('cal', 'logrank')
POSITIONS = tuple(range(9, 150, 20))
CONTRASTS = ('mean', 'interaction')
SHAPE = (6, 4, 4, 3, 1557, 8, 3)


def aggregate(v):
    """Output axes are panel, model, condition, start, order, position, metric."""
    assert v.shape == SHAPE and v.dtype == np.float64 and np.isfinite(v).all()
    cal, lr, acc = np.moveaxis(v, -1, 0)
    assert np.all((lr >= 0) & (lr <= cal + 1e-10))
    assert np.array_equal(acc, lr == 0)
    for k in (1, 2):
        np.testing.assert_array_equal(v[:, :, 2:, 0], v[:, :, 2:, k])
    g, s, l = (a.mean(axis=4) for a in np.split(v, [1024, 1281], axis=4))
    p = np.stack((g, (s+l)/2)).transpose(0, 3, 4, 1, 2, 5, 6)
    return np.concatenate((p, p[:, :, 1:3].mean(2, keepdims=True)), axis=2)


def scores(x):
    cal, lr, accuracy = x
    return dict(cal=cal, ppl=np.exp(cal), logrank=lr, accuracy=accuracy)


def differences(p):
    pooled_effect = p[:, :2, 3, ..., :2] - p[:, :2, 0, ..., :2]
    dot, radial = np.moveaxis(pooled_effect.mean(axis=-2), 1, 0)
    return np.moveaxis(np.stack(((dot+radial)/2, radial-dot)), -1, 2)


def tables(v, n=200000):
    p = aggregate(v)
    delta = differences(p)
    lo, hi = intervals(delta, n)
    tests, paired, cells, means, positions = [], [], [], [], []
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
            for c, condition in enumerate(CONDITIONS):
                key = dict(panel=panel, arch=arch, condition=condition)
                block = p[h, a, c]
                z = block.mean(axis=2)
                means.append(dict(**key, **scores(z.mean((0, 1)))))
                for s, o in np.ndindex(6, 4):
                    cells.append(dict(**key, seed=49201+s, order=o, **scores(z[s, o])))
                for i, row in zip(POSITIONS, block.mean((0, 1))):
                    positions.append(dict(**key, position=i, **scores(row)))
    return dict(tests=tests, scores=means, cells=cells, contrasts=paired, positions=positions)


def self_test():
    base = np.empty((1, 1, *SHAPE[2:]))
    base[...] = [4., 1., 0.]
    base[..., 1024:1281, :, 0] += .25
    base[..., 1281:, :, 0] += .75
    base[..., 7, 0] += 1.
    base[:, :, 0, 1, ..., :2] += [.25, .125]
    base[:, :, 0, 2, ..., :2] += [.75, .375]
    base[:, :, 1, 1:, ..., :2] += [1., .5]
    v = np.broadcast_to(base, SHAPE)
    out = tables(v, 101)
    assert {k: len(t) for k, t in out.items()} == dict(tests=8, scores=32, cells=768,
                                                        contrasts=192, positions=256)
    for r in out['tests']:
        expect = (.75 if r['contrast'] == 'mean' else .5) * (1. if r['metric'] == 'cal' else .5)
        assert r['joint'] == 'win' and (r['lo'], r['estimate'], r['hi']) == (expect,)*3
    for r in out['scores'] + out['positions']:
        x = 4. if r['panel'] == 'grants' else 4.5
        x += float(r['position'] == 149) if 'position' in r else .125
        x += {'dot': [0., .25, .75, .5], 'radial': [0., 1., 1., 1.]}.get(
            r['arch'], [0.]*4)[CONDITIONS.index(r['condition'])]
        assert r['cal'] == x and r['ppl'] == np.exp(x)
    # Isolate one cell of the interaction, then verify the local gate fails closed.
    p = aggregate(v)
    p[0, 1, 3, 4, 2, :, 1] -= 1.
    d = differences(p)
    assert d[1, 0, 1, 4, 2] == -.75 and (d[1] < 0).sum() == 1
    base[0, 0, 2, 1, 0, 0, 0] += .001
    try:
        aggregate(v)
    except AssertionError:
        pass
    else:
        raise AssertionError('A local score changed without rejection')
    print('Passed donor pooling, city weights, position means, factorial contrasts, cell ordering and local gate.')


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

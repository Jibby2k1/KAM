"""Recompute paired cell means and bootstrap endpoints with a different contraction."""
import csv
import numpy as np


def effects(full, local):
    assert full.shape == local.shape
    result = {}
    for wi, width in enumerate((192, 384)):
        for ai, arch in enumerate(('dot', 'radial')):
            for metric, col in [('cal', 1), ('logrank', 3)]:
                a = full[:, :, wi, ai, :, :, col]
                b = local[:, :, wi, ai, :, :, col]
                prefix = f'{width}-{arch}-'
                result[prefix+'clamp', metric] = a[:, :, 4] - a[:, :, 2]
                result[prefix+'plain', metric] = a[:, :, 0] - a[:, :, 2]
                result[prefix+'interaction', metric] = (
                    (a[:, :, 4]-b[:, :, 4]) - (a[:, :, 2]-b[:, :, 2]))
    return result


def bootstrap(delta):
    n = delta.shape[-1]
    rng = np.random.Generator(np.random.PCG64(50377))
    starts = rng.integers(6, size=(50000, 6), dtype=np.int64)
    orders = rng.integers(4, size=(50000, 4), dtype=np.int64)
    flat = delta.transpose(3, 0, 1, 2).reshape(n, -1)
    draws = []
    for i in range(0, len(starts), 250):
        docs = rng.integers(n, size=(250, n), dtype=np.int64)
        counts = np.stack([np.bincount(a, minlength=n) for a in docs])
        data = (counts.astype(float) @ flat).reshape(250, 24, 6, 4).transpose(0, 2, 3, 1)
        batch = data[np.arange(250)[:, None, None],
                     starts[i:i+250, :, None], orders[i:i+250, None, :]]
        draws.append(batch.mean((1, 2))/n)
    return np.quantile(np.concatenate(draws), [.05/48, 1-.05/48], axis=0, method='linear')


def audit(full, local, rows, pairs):
    d = effects(full, local)
    keys = [(r['contrast'], r['metric']) for r in rows]
    assert len(keys) == 24 and set(d) == set(keys)
    delta = np.stack([d[key] for key in keys])
    np.testing.assert_allclose(delta.mean((1, 2, 3)), [float(r['estimate']) for r in rows],
                               atol=1e-12, rtol=0)
    cells = {(r['contrast'], r['metric'], int(r['seed']), int(r['order'])):
             float(r['estimate']) for r in pairs}
    assert len(cells) == len(pairs) == 576
    expected = [[[cells[label, metric, s, o] for o in range(4)]
                 for s in range(50111, 50117)] for label, metric in keys]
    np.testing.assert_allclose(delta.mean(-1), expected, atol=1e-12, rtol=0)
    bounds = bootstrap(delta)
    np.testing.assert_allclose(bounds, [[float(r[k]) for r in rows] for k in ('lo', 'hi')],
                               atol=1e-11, rtol=0)
    print('Independent computation reproduced 576 paired cells, 24 estimates and 48 interval endpoints.')


if __name__ == '__main__':
    from replay import load, local
    with open('tests.csv') as f, open('contrasts.csv') as g:
        audit(load(), local(), list(csv.DictReader(f)), list(csv.DictReader(g)))

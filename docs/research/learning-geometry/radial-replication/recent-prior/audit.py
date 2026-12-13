"""Recompute paired cell means and bootstrap endpoints with a different contraction."""
import csv
import numpy as np


def effects(main):
    assert main.shape[:5] == (6, 4, 4, 2, 5) and main.shape[-1] == 5
    result = {}
    # Flatten context x variant using five consecutive columns per context.
    weights = {
        'full-plain': {5: 1, 10: -1},
        'local-plain': {0: 1, 10: -1},
        'spread-plain': {15: 1, 10: -1},
        'clamp': {14: 1, 12: -1},
        'local-ss': {2: 1, 12: -1},
        'interaction': {14: 1, 9: -1, 7: 1, 12: -1},
        'plain': {10: 1, 12: -1},
    }
    for ai, arch in enumerate(('dot', 'radial')):
        for metric, col in [('cal', 1), ('logrank', 3)]:
            x = main[:, :, :, ai, :, :, col].reshape(6, 4, 20, -1)
            for name, coef in weights.items():
                result[arch+'-'+name, metric] = sum(v*x[:, :, k] for k, v in coef.items())
    return result


def bootstrap(delta):
    n = delta.shape[-1]
    rng = np.random.Generator(np.random.PCG64(50677))
    starts = rng.integers(6, size=(50000, 6), dtype=np.int64)
    orders = rng.integers(4, size=(50000, 4), dtype=np.int64)
    flat = delta.transpose(3, 0, 1, 2).reshape(n, -1)
    draws = []
    for i in range(0, len(starts), 250):
        docs = rng.integers(n, size=(250, n), dtype=np.int64)
        counts = np.stack([np.bincount(a, minlength=n) for a in docs])
        data = (counts.astype(float) @ flat).reshape(250, 28, 6, 4).transpose(0, 2, 3, 1)
        batch = data[np.arange(250)[:, None, None],
                     starts[i:i+250, :, None], orders[i:i+250, None, :]]
        draws.append(batch.mean((1, 2))/n)
    return np.quantile(np.concatenate(draws), [.05/56, 1-.05/56], axis=0, method='linear')


def audit(main, rows, pairs):
    d = effects(main)
    keys = [(r['contrast'], r['metric']) for r in rows]
    assert len(keys) == 28 and set(d) == set(keys)
    delta = np.stack([d[key] for key in keys])
    np.testing.assert_allclose(delta.mean((1, 2, 3)), [float(r['estimate']) for r in rows],
                               atol=1e-12, rtol=0)
    cells = {(r['contrast'], r['metric'], int(r['seed']), int(r['order'])):
             float(r['estimate']) for r in pairs}
    assert len(cells) == len(pairs) == 672
    expected = [[[cells[label, metric, s, o] for o in range(4)]
                 for s in range(50111, 50117)] for label, metric in keys]
    np.testing.assert_allclose(delta.mean(-1), expected, atol=1e-12, rtol=0)
    bounds = bootstrap(delta)
    np.testing.assert_allclose(bounds, [[float(r[k]) for r in rows] for k in ('lo', 'hi')],
                               atol=1e-11, rtol=0)
    print('Independent computation reproduced 672 paired cells, 28 estimates and 56 interval endpoints.')


if __name__ == '__main__':
    from replay import load
    with open('tests.csv') as f, open('contrasts.csv') as g:
        audit(load(), list(csv.DictReader(f)), list(csv.DictReader(g)))

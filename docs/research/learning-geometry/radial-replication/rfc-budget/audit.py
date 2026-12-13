"""Recompute paired cell means and bootstrap endpoints with a different contraction."""
import csv
import numpy as np


def effects(main):
    assert main.shape[:6] == (6, 4, 2, 2, 2, 3) and main.shape[-1] == 5
    result = {}
    for ci, context in enumerate(('local', 'full')):
        for ai, arch in enumerate(('dot', 'radial')):
            for metric, col in [('cal', 1), ('logrank', 3)]:
                a = main[:, :, ci, ai, :, :, :, col]
                prefix = f'{context}-{arch}-'
                for b, budget in enumerate((2, 4)):
                    plain, signed, bounded = np.moveaxis(a[:, :, b], 2, 0)
                    result[prefix+f'{budget}-clamp', metric] = bounded - signed
                    result[prefix+f'{budget}-plain', metric] = plain - signed
                # Difference of temporal changes rather than change in differences.
                change = a[:, :, 1] - a[:, :, 0]
                result[prefix+'change', metric] = change[:, :, 2] - change[:, :, 1]
    return result


def bootstrap(delta):
    n = delta.shape[-1]
    rng = np.random.Generator(np.random.PCG64(50477))
    starts = rng.integers(6, size=(50000, 6), dtype=np.int64)
    orders = rng.integers(4, size=(50000, 4), dtype=np.int64)
    flat = delta.transpose(3, 0, 1, 2).reshape(n, -1)
    draws = []
    for i in range(0, len(starts), 250):
        docs = rng.integers(n, size=(250, n), dtype=np.int64)
        counts = np.stack([np.bincount(a, minlength=n) for a in docs])
        data = (counts.astype(float) @ flat).reshape(250, 40, 6, 4).transpose(0, 2, 3, 1)
        batch = data[np.arange(250)[:, None, None],
                     starts[i:i+250, :, None], orders[i:i+250, None, :]]
        draws.append(batch.mean((1, 2))/n)
    return np.quantile(np.concatenate(draws), [.05/80, 1-.05/80], axis=0, method='linear')


def audit(main, rows, pairs):
    d = effects(main)
    keys = [(r['contrast'], r['metric']) for r in rows]
    assert len(keys) == 40 and set(d) == set(keys)
    delta = np.stack([d[key] for key in keys])
    np.testing.assert_allclose(delta.mean((1, 2, 3)), [float(r['estimate']) for r in rows],
                               atol=1e-12, rtol=0)
    cells = {(r['contrast'], r['metric'], int(r['seed']), int(r['order'])):
             float(r['estimate']) for r in pairs}
    assert len(cells) == len(pairs) == 960
    expected = [[[cells[label, metric, s, o] for o in range(4)]
                 for s in range(50411, 50417)] for label, metric in keys]
    np.testing.assert_allclose(delta.mean(-1), expected, atol=1e-12, rtol=0)
    bounds = bootstrap(delta)
    np.testing.assert_allclose(bounds, [[float(r[k]) for r in rows] for k in ('lo', 'hi')],
                               atol=1e-11, rtol=0)
    print('Independent computation reproduced 960 paired cells, 40 estimates and 80 interval endpoints.')


if __name__ == '__main__':
    from replay import load
    with open('tests.csv') as f, open('contrasts.csv') as g:
        audit(load(), list(csv.DictReader(f)), list(csv.DictReader(g)))

"""Independently reconstruct the treatment matrix and paired test endpoints."""
import csv
from pathlib import Path
import numpy as np
from replay import gate, read


def extract():
    # Index by schedule name, independently of the primary array layout.
    records = {}
    for width in (192,384):
     for arch in ('dot', 'radial'):
        for schedule in ('ss', 'sc', 'cs', 'cc'):
            prior = schedule in ('ss', 'cc')
            folder = Path('../xpiecewidthtransfer-v1/receipts') if prior else Path('receipts')
            score_key = 'alt' if schedule in ('ss', 'cs', 'sc') else 'score2048'
            a = np.empty((6, 4, 1024, 2))
            for s, o in np.ndindex(6, 4):
                p = folder / f'{width}-{schedule}{arch}-{50111+s}-{o}-L.npz'
                with read(p) as z:
                    a[s, o] = z[score_key][:, [1, 3]]
            records[width,arch, schedule] = a
    return records


def independent(records):
    differences = {}
    # Weights on the ordered treatment cells SS, SC, CS, CC.
    designs = {'early': (-.5, -.5, .5, .5), 'late': (-.5, .5, -.5, .5),
               'interaction': (1, -1, -1, 1), 'only': (0, -1, 0, 1),
               'timing': (0, -1, 1, 0)}
    for width in (192,384):
     for arch in ('dot', 'radial'):
        a = np.stack([records[width,arch, rule] for rule in ('ss', 'sc', 'cs', 'cc')])
        for name, weights in designs.items():
            result = np.einsum('i,iabcd->abcd', weights, a)
            for j, metric in enumerate(('cal', 'logrank')):
                differences[f'{width}-{arch}-{name}', metric] = result[..., j]
    return differences


def bootstrap(delta):
    n = delta.shape[-1]
    rng = np.random.Generator(np.random.PCG64(50277))
    s = rng.integers(6, size=(50000, 6), dtype=np.int64)
    o = rng.integers(4, size=(50000, 4), dtype=np.int64)
    v = delta.transpose(3, 0, 1, 2).reshape(n, -1)
    draws = []
    for i in range(0, len(s), 250):
        docs = rng.integers(n, size=(250, n), dtype=np.int64)
        counts = np.stack([np.bincount(a, minlength=n) for a in docs])
        data = (counts.astype(float) @ v).reshape(250, 40, 6, 4).transpose(0, 2, 3, 1)
        batch = data[np.arange(250)[:, None, None], s[i:i+250, :, None], o[i:i+250, None, :]]
        draws.append(batch.mean((1, 2))/n)
    return np.quantile(np.concatenate(draws), [.000625, .999375], axis=0, method='linear')


def audit(records, rows, pairs):
    diff = independent(records)
    keys = [(r['contrast'], r['metric']) for r in rows]
    assert len(keys) == 40 and set(diff) == set(keys)
    delta = np.stack([diff[k] for k in keys])
    np.testing.assert_allclose(delta.mean((1, 2, 3)), [float(r['estimate']) for r in rows],
                               atol=1e-12, rtol=0)
    cells = {(r['contrast'], r['metric'], int(r['seed']), int(r['order'])):
             float(r['estimate']) for r in pairs}
    assert len(cells) == len(pairs) == 960
    expected = [[[cells[label, metric, s, o] for o in range(4)]
                 for s in range(50111, 50117)] for label, metric in keys]
    np.testing.assert_allclose(delta.mean(-1), expected, atol=1e-12, rtol=0)
    bounds = bootstrap(delta)
    np.testing.assert_allclose(bounds, [[float(r[k]) for r in rows] for k in ('lo','hi')],
                               atol=1e-11, rtol=0)
    print('Independent computation reproduced 960 paired cells, 40 estimates and 80 interval endpoints.')


if __name__ == '__main__':
    gate()
    with open('tests.csv') as f, open('contrasts.csv') as g:
        audit(extract(), list(csv.DictReader(f)), list(csv.DictReader(g)))

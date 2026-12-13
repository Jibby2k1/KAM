"""Read-only check of paired rank and loss decisions from archived arrays."""
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
PREV = BASE.parent / 'xpiecerank-v1'
TAPES = BASE.parent / 'xpiecemarginal-v1'
STEPS = (0, 32, 128, 512, 1024, 1536, 2048)
N = 180000
PAIRS = [(a + '-' + x, a + '-' + y) for a in ('dot', 'radial')
         for x, y in ('UC', 'PC', 'UL')] + [('radial-U', 'dot-U')]
CITIES = ('denver', 'king', 'alameda')


def load_fit(directory, filename):
    p = directory / 'receipts' / filename
    expected, name = Path(str(p) + '.sha256').read_text().split()
    assert name == filename and sha256(p.read_bytes()).hexdigest() == expected, p
    return np.load(p, allow_pickle=False)


def reconstruct(z):
    # Use raw loss, fitted offset and slack rather than the tabulated endpoints.
    assert np.isfinite(z).all() and np.all(z[..., 7] >= 0)
    nll = z[..., 0] - z[..., 8]
    logrank = nll - z[..., 7]
    np.testing.assert_allclose(z[..., 1], nll, atol=2e-13, rtol=0)
    np.testing.assert_allclose(z[..., 3], logrank, atol=2e-13, rtol=0)
    return np.stack((nll, logrank), axis=-1)


def read_run(model, seed):
    arch, arm = model.split('-')
    name = f'{arch}-{seed}-{arm}.npz'
    new = arm in 'UP'
    with load_fit(TAPES, name) as ref, load_fit(BASE if new else PREV, name) as txt, \
            load_fit(BASE if new else PREV / 'transfer', name) as mtg:
        assert ref['trace'].shape == (7,) and ref['rows'].shape[0] == 2048
        for key in ('trace', 'rows', 'init', 'head'):
            np.testing.assert_array_equal(txt[key], ref[key])
            np.testing.assert_array_equal(mtg[key], ref[key])
        for step in STEPS:
            dev = txt[f'dev{step}']
            np.testing.assert_array_equal(dev, mtg[f'dev{step}'])
            assert .5 <= dev[0] <= 2 and np.isfinite(dev).all()
            if step in (0, 1024, 2048):
                assert dev[0] == ref[f'scale{step}']
            first = reconstruct(txt[f'score{step}'])
            second = reconstruct(mtg[f'held{step}' if new else f'score{step}'])
            assert first.shape == (5, 8, 2) and second.shape == (616, 2)
        return first.reshape(40, 2), second


def months():
    result = []
    for city, n in zip(CITIES, (365, 112, 139)):
        for suffix in ('.npy', '-month.npy'):
            p = city + suffix
            assert (BASE / p).read_bytes() == (PREV / 'transfer' / p).read_bytes()
        m = np.load(BASE / (city + '-month.npy'))
        assert m.shape == (n,)
        result.append(m)
    grid = np.unique(np.concatenate(result))
    assert len(grid) == 104
    return [np.searchsorted(grid, m) for m in result]


def sample(rng, k, rows=N):
    return rng.multinomial(k, np.full(k, 1. / k), size=rows).astype('int16')


def summarize(panel, raw, labels):
    # Stack every contrast in one operation, sharing weights across metrics.
    diff = np.stack([raw[a] - raw[b] for a, b in PAIRS], axis=2)
    diff = diff.reshape(9, -1, 14)
    speech = panel == 'speech'
    rng = np.random.Generator(np.random.PCG64(49140 if speech else 49139))
    starts = sample(rng, 9)
    if speech:
        chunks = np.split(diff, [365, 477], axis=1)
        weights = sample(rng, 104)
        while True:
            invalid = np.zeros(N, dtype=bool)
            for idx in labels:
                invalid |= (weights @ np.bincount(idx, minlength=104)) == 0
            if not invalid.any():
                break
            weights[invalid] = sample(rng, 104, int(invalid.sum()))
    else:
        chunks = np.split(diff, 5, axis=1)
        weights = np.concatenate([sample(rng, 8) for _ in chunks], axis=1)
    means = np.stack([x.mean(1) for x in chunks])
    paired = means.mean(0)
    points = paired.mean(0)
    draws = np.empty((N, 14))
    for start in range(0, N, 1000):
        section = slice(start, start+1000)
        w = weights[section]
        if speech:
            parts = [w[:, idx] for idx in labels]
            w = np.hstack([p / p.sum(1, keepdims=True) for p in parts]) / 3
        else:
            w = w / 40
        vals = (w @ diff.transpose(1, 0, 2).reshape(len(w[0]), -1)).reshape(-1, 9, 14)
        draws[section] = (starts[section, :, None] * vals).sum(1) / 9
    # Confirm percentile interpolation directly from order statistics.
    draws.sort(axis=0)
    def percentile(f):
        k, rem = divmod((N-1)*f, 1.)
        k = int(k)
        return draws[k] * (1-rem) + draws[k+1] * rem
    lower, upper = percentile(.025/28), percentile(1-.025/28)
    for j in range(14):
        a, b = PAIRS[j//2]
        metric = ('cal', 'logrank')[j%2]
        wins = int((paired[:, j] < 0).sum())
        losses = int((paired[:, j] > 0).sum())
        status = 'unresolved'
        if upper[j] < 0 and wins >= 8 and (not speech or means[:, :, j].mean(1).max() < 0):
            status = 'win'
        if lower[j] > 0 and losses >= 8 and (not speech or means[:, :, j].mean(1).min() > 0):
            status = 'loss'
        yield (panel, a, b, metric), (points[j], lower[j], upper[j]), wins, status


def main():
    labels = months()
    records = {}
    with (BASE / 'tests.csv').open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ('panel', 'first', 'second', 'metric'))
            assert key not in records, key
            records[key] = row
    assert len(records) == 28
    data = {name: [read_run(name, s) for s in range(46101, 46110)]
            for name in sorted({x for pair in PAIRS for x in pair})}
    print('Matched all 72 original tapes, 504 fingerprints and available temperatures.')
    for ix, panel in enumerate(('text', 'speech')):
        raw = {name: np.stack([pair[ix] for pair in fits]) for name, fits in data.items()}
        for key, values, wins, status in summarize(panel, raw, labels):
            tab = records.pop(key)
            recorded = [float(tab[k]) for k in ('estimate', 'lo', 'hi')]
            np.testing.assert_allclose(recorded, values, atol=1e-11, rtol=0, err_msg=str(key))
            assert int(tab['wins']) == wins and tab['decision'] == status, (key, wins, status)
    assert not records
    print('Verified 28 paired estimates, adjusted intervals, seed counts and decisions.')


if __name__ == '__main__':
    main()

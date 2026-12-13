"""Secondary city analysis. Run in the study directory after accounting."""
import csv
from pathlib import Path
import numpy as np
from replay import gate, name, read, steps

arms = ('radial-C', 'dot-C', 'radial-L', 'dot-L')
labels = ('raw cal accuracy logrank mrr topchange rankchange slack offset '
          'rare rare_cal rare_rank common_cal common_rank competition tail').split()
cities = ('Seattle', 'Long Beach')
contrasts = {
    'radial-dot_L': (0, 0, 1, -1),
    'interaction': (1, -1, -1, 1),
    'C-L_radial': (1, 0, -1, 0),
    'C-L_dot': (0, 1, 0, -1),
    'radial-dot_C_descriptive': (1, -1, 0, 0),
}
tested = list(contrasts)[:4]
metrics = (1, 3)


def save(p, rows):
    with open(p + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def load_panel():
    gate()
    data = []
    for i in range(36):
        arch, objective = arms[i // 9].split('-')
        assert name(i) == f'{arch}-{46101+i%9}-{objective}.npz'
        with read(Path('receipts') / name(i)) as d:
            block = np.stack([d[f'score{j}'] for j in steps])
        assert block.shape == (7, 533, 16)
        if i < 18:
            with read(Path('../xpiececityhold-v1/receipts') / name(i)) as original:
                previous = np.stack([original[f'score{j}'] for j in steps])
            np.testing.assert_allclose(block[..., :14], previous, atol=1e-11, rtol=0)
        data.append(block)
    v = np.stack(data).reshape(4, 9, 7, 533, 16)
    assert np.isfinite(v).all() and v[..., 14:].min() >= -1e-10
    for j, k, h in [(1, 3, 7), (0, 1, 8), (1, 10, 12), (3, 11, 13), (7, 14, 15)]:
        np.testing.assert_allclose(v[..., j], v[..., k] + v[..., h], atol=1e-11, rtol=0)
    np.testing.assert_array_equal(v[:2, :, 0], v[2:, :, 0])
    return np.split(v, [257], axis=3)


def describe(by):
    scores, starts, deltas = [], [], []
    for city, u in zip((*cities, 'Equal city'), [*by, by.mean(0)]):
        for i, arm in enumerate(arms):
            for j, step in enumerate(steps):
                a = u[i, :, j].mean(0)
                scores.append(dict(city=city, arm=arm, step=step, ppl=np.exp(a[1]),
                                   raw_ppl=np.exp(a[0]), **dict(zip(labels, a))))
                for h, b in enumerate(u[i, :, j]):
                    starts.append(dict(city=city, arm=arm, step=step, seed=46101+h,
                                       **dict(zip(labels, b))))
        for key, coeff in contrasts.items():
            delta = np.einsum('a,asjm->jm', coeff, u) / 9
            for step, row in zip(steps, delta):
                deltas.append(dict(city=city, contrast=key, step=step, **dict(zip(labels, row))))
    save('scores', scores)
    save('starts', starts)
    save('decomposition', deltas)


def intervals(parts, months, N=200000):
    grid = np.unique(np.concatenate(months))
    assert len(grid) == 104
    groups = [np.searchsorted(grid, m) for m in months]
    g = np.random.Generator(np.random.PCG64(49167))

    def weights(n, size):
        m = g.integers(0, n, size=(size, n))
        return np.bincount((m + np.arange(size)[:, None]*n).ravel(),
                           minlength=n*size).reshape(size, n)

    sw = weights(9, N)
    mw = weights(104, N)
    counts = np.stack([np.bincount(ix, minlength=104) for ix in groups])
    while True:
        bad = (mw @ counts.T == 0).any(1)
        if not bad.any():
            break
        mw[bad] = weights(104, bad.sum())
    samples = np.zeros((N, 8))
    for i, (p, ix) in enumerate(zip(parts, groups)):
        assert p.shape[3] == len(ix)
        z = np.stack([np.einsum('a,asm->sm', contrasts[key], p[:, :, -1, :, k])
                      for key in tested for k in metrics])
        totals = np.stack([np.bincount(ix, s, minlength=104)
                           for s in z.reshape(-1, len(ix))]).reshape(8, 9, 104)
        den = mw @ counts[i]
        for h in range(0, N, 5000):
            sl = slice(h, h+5000)
            samples[sl] += np.einsum('ns,ksm,nm->nk', sw[sl], totals, mw[sl],
                                     optimize=True) / den[sl, None] / 18
    return np.quantile(samples, [.025/8, 1-.025/8], axis=0)


def decisions(by, bounds):
    lo, hi = bounds
    tests = []
    for key in tested:
        rows = []
        for k in metrics:
            i = len(tests) + len(rows)
            diff = np.einsum('a,cas->cs', contrasts[key], by[:, :, :, -1, k])
            u, cm = diff.mean(0), diff.mean(1)
            sign = ('win' if hi[i] < 0 and sum(u < 0) >= 8 and max(cm) < 0 else
                    'loss' if lo[i] > 0 and sum(u > 0) >= 8 and min(cm) > 0 else 'unresolved')
            rows.append(dict(metric=key+'_'+labels[k], estimate=u.mean(), lo=lo[i], hi=hi[i],
                             wins=sum(u < 0), losses=sum(u > 0), decision=sign,
                             seattle=cm[0], longbeach=cm[1]))
        joint = rows[0]['decision'] if rows[0]['decision'] == rows[1]['decision'] else 'unresolved'
        for row in rows:
            row['joint'] = joint
            print(row['metric'], np.round([1000*row[x] for x in
                  ('estimate', 'lo', 'hi', 'seattle', 'longbeach')], 5), row['wins'], joint)
        tests.extend(rows)
    save('tests', tests)


def main():
    parts = load_panel()
    by = np.stack([a.mean(3) for a in parts])
    months = [np.load(c+'-month.npy') for c in ('seattlecitycouncil', 'longbeachcc')]
    describe(by)
    decisions(by, intervals(parts, months))


if __name__ == '__main__':
    main()

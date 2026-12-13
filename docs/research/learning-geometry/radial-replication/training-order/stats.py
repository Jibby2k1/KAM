"""Paired crossed training experiment on fixed panels. Run after collection."""
import csv
import numpy as np

SEEDS = tuple(range(49201, 49207))
ORDERS = ((47001, 47002), (49211, 49212), (49213, 49214), (49215, 49216))
STEPS = (0, 32, 128, 512, 1024, 1536, 2048)
PANELS = ('grants', 'meetings')
METRICS = ('cal', 'logrank')
LABELS = ('raw cal accuracy logrank mrr topchange rankchange slack offset '
          'rare rare_cal rare_rank common_cal common_rank competition tail').split()


def save(name, rows):
    with open(name + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(v):
    assert v.shape == (2, 6, 4, 7, 1557, 16) and np.isfinite(v).all()
    for total, a, b in [(1, 3, 7), (0, 1, 8), (1, 10, 12), (3, 11, 13), (7, 14, 15)]:
        np.testing.assert_allclose(v[..., total], v[..., a] + v[..., b], atol=1e-11, rtol=0)
    g, s, l = (x.mean(axis=-2, dtype=np.float64)
               for x in np.split(v, [1024, 1281], axis=-2))
    return np.stack((g, (s + l)/2))


def scores(x):
    return dict(ppl=np.exp(x[1]), raw_ppl=np.exp(x[0]), **dict(zip(LABELS, x)))


def describe(p):
    means, cells, savings = [], [], []
    for panel, arms in zip(PANELS, p):
        for k, step in enumerate(STEPS):
            for arch, a in zip(('dot', 'radial'), arms):
                means.append(dict(panel=panel, arch=arch, step=step,
                                  **scores(a[:, :, k].mean((0, 1)))))
            for i, seed in enumerate(SEEDS):
                for j, (e1, e2) in enumerate(ORDERS):
                    key = dict(panel=panel, seed=seed, order=j, step=step, epoch1=e1, epoch2=e2)
                    d, r = map(scores, arms[:, i, j, k])
                    cells.extend([dict(**key, arch='dot', **d), dict(**key, arch='radial', **r)])
                    # All signed differences use dot minus radial, including accuracy and MRR.
                    savings.append(dict(**key, **{m: d[m] - r[m] for m in d}))
    save('scores', means)
    save('cells', cells)
    save('savings', savings)


def intervals(delta, n=200000):
    """Draw one crossed grid per replicate and apply it to all four contrasts."""
    assert delta.shape == (2, 2, 6, 4)
    rng = np.random.Generator(np.random.PCG64(49221))

    def weights(k):
        x = rng.integers(k, size=(n, k)) + np.arange(n)[:, None]*k
        return np.bincount(x.ravel(), minlength=n*k).reshape(n, k)

    s = weights(6)
    o = weights(4)
    draws = np.einsum('ni,pmij,nj->npm', s, delta, o) / 24
    return np.quantile(draws, [.025/4, 1 - .025/4], axis=0)


def effects(x):
    grand = x.mean()
    s = x.mean(axis=1, keepdims=True) - grand
    o = x.mean(axis=0, keepdims=True) - grand
    residual = x - grand - s - o
    np.testing.assert_allclose(residual.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(residual.mean(1), 0, atol=1e-12)
    ss = np.array([(s*s).sum()*4, (o*o).sum()*6, (residual**2).sum()])
    total = ((x - grand)**2).sum()
    np.testing.assert_allclose(ss.sum(), total, rtol=1e-11, atol=1e-24)
    fractions = ss / total if total else ('', '', '')
    return dict(seed_fraction=fractions[0], order_fraction=fractions[1],
                interaction_fraction=fractions[2], seed_ss=ss[0], order_ss=ss[1],
                interaction_ss=ss[2], total_ss=total), s[:, 0], o[0], residual


def verdict(x, lo, hi):
    # x has shape (one or both metrics, six starts, four orders).
    s, o = x.mean(axis=2), x.mean(axis=1)
    if np.all(lo > 0) and np.all(o > 0) and np.all(s > 0, axis=0).sum() >= 5:
        return 'win'
    if np.all(hi < 0) and np.all(o < 0) and np.all(s < 0, axis=0).sum() >= 5:
        return 'loss'
    return 'unresolved'


def infer(p):
    d = p[:, 0, :, :, -1] - p[:, 1, :, :, -1]
    delta = np.moveaxis(d[..., [1, 3]], -1, 1)
    lo, hi = intervals(delta)
    tests, decomp, terms, agreement = [], [], [], []
    for h, panel in enumerate(PANELS):
        joint = verdict(delta[h], lo[h], hi[h])
        for m, metric in enumerate(METRICS):
            x = delta[h, m]
            key = dict(panel=panel, metric=metric)
            tests.append(dict(**key, estimate=x.mean(), lo=lo[h, m], hi=hi[h, m],
                              positive_starts=(x.mean(1) > 0).sum(),
                              positive_orders=(x.mean(0) > 0).sum(), positive_cells=(x > 0).sum(),
                              decision=verdict(x[None], lo[h, m], hi[h, m]), joint=joint,
                              both_positive_starts=(delta[h].mean(2) > 0).all(0).sum(),
                              both_positive_orders=(delta[h].mean(1) > 0).all(0).sum()))
            detail, s, o, residual = effects(x)
            decomp.append(dict(**key, **detail))
            for i, seed in enumerate(SEEDS):
                for j in range(4):
                    terms.append(dict(**key, seed=seed, order=j, saving=x[i, j], mean=x.mean(),
                                      seed_effect=s[i], order_effect=o[j], interaction=residual[i, j]))
    for m, metric in enumerate((*METRICS, 'both')):
        x = delta if m == 2 else delta[:, m:m+1]
        g, c = (x > 0).all(1)
        agreement.append(dict(metric=metric, cells=g.size, both_positive=(g & c).sum(),
                              grants_only=(g & ~c).sum(), meetings_only=(~g & c).sum(),
                              neither_positive=(~g & ~c).sum(), both_negative=(x < 0).all((0, 1)).sum()))
    save('tests', tests)
    save('decomposition', decomp)
    save('effects', terms)
    save('concordance', agreement)


if __name__ == '__main__':
    from replay import load
    panels = aggregate(load())
    describe(panels)
    infer(panels)

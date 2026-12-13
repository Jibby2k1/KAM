"""Paired incremental prediction on fixed panels. Run --self-test for fixtures only.

All loss differences use natural units. A positive saving favors the candidate.
Counts in bins.csv are target appearances summed over 24 fitted triplets. Shares,
means and losses use the panel's target weights, including equal city weights.
"""
import csv
import sys
import numpy as np

PANELS = ('grants', 'meetings')
REFS = (2, 1)
CANDIDATES = ('dot', 'radial')
MODELS = ('C', 'D', 'B', 'dot', 'radial', 'Pdot', 'Pradial', 'Qdot', 'Qradial')
CONTRASTS = ('C-Pradial', 'B-Pradial', 'Pdot-Pradial', 'g_radial', 'g_radial-g_dot')
SHAPES = dict(weight=(2,), thresholds=(2, 4), losses=(2, 1557, 9),
              rare_losses=(2, 1557, 9), nrare=(1557,),
              bins=(2, 1557, 2, 5, 3), clip=(2, 1557, 2, 4))


def save(name, rows):
    with open(name+'.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(data):
    for k, shape in SHAPES.items():
        x = data[k]
        assert x.shape == (6, 4, *shape) and np.isfinite(x).all(), k
    w, cut, loss, rare, nr, bins, clip = [data[k] for k in SHAPES]
    assert (w >= 0).all() and (w <= 1).all()
    assert (cut >= 0).all() and (np.diff(cut, axis=-1) >= 0).all()
    assert (nr >= 0).all() and (nr <= 150).all() and (nr == np.floor(nr)).all()
    assert (nr == nr[0, 0]).all()
    assert (rare >= -1e-12).all() and (rare <= loss+1e-12).all()
    assert np.all((nr[:, :, None, :, None] > 0) | (np.abs(rare) < 1e-12))
    assert (clip >= 0).all() and (clip[..., :3] <= 1+1e-12).all()
    assert (clip[..., 1]+clip[..., 2] <= 1+1e-12).all()
    assert (bins[..., :2] >= 0).all()
    assert (bins[..., 0] == np.floor(bins[..., 0])).all()
    assert (bins[..., 0].sum(-1) == 150).all()
    assert ((bins[..., :1] > 0) | (bins[..., 1:] == 0)).all()
    # The same token-wise g is obtained from the full distributions and the bins.
    g = loss[..., 7:9] - loss[..., 5:7]
    np.testing.assert_allclose(bins[..., 2].sum(-1)/150, g, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(bins[..., 1].sum(-1)/150, clip[..., 3], atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(g, (loss[..., 2:3]-loss[..., 5:7]) -
                               (loss[..., 2:3]-loss[..., 7:9]), atol=1e-12, rtol=0)


def panels(x):
    """Input starts × orders × references × documents × optional extra axes."""
    grants, seattle, longbeach = np.split(x, [1024, 1281], axis=3)
    a, b, c = (v.mean(3, dtype=np.float64) for v in (grants, seattle, longbeach))
    return np.stack([a, (b+c)/2])


def counts(x):
    """Integer, unweighted appearances. The weighted denominator is separate."""
    return np.stack([a.sum(3, dtype=np.int64) for a in np.split(x, [1024], axis=3)])


def cell(i, j):
    return dict(seed=49201+i, anchor=49401+i, order=j)


def differences(loss):
    gr = loss[..., 8] - loss[..., 6]
    gd = loss[..., 7] - loss[..., 5]
    return np.stack([loss[..., 0]-loss[..., 6], loss[..., 2]-loss[..., 6],
                     loss[..., 5]-loss[..., 6], gr, gr-gd], axis=-1)


def ratio(x, y):
    return x/y if y > 0 else ''


def bin_record(key, k, vector, count):
    share, residual, saving = vector
    return dict(**key, bin=k+1, count=int(count), share=share,
                residual2=ratio(residual, share), saving=ratio(saving, share))


def clip_record(key, vector, saving):
    t, below, above, residual = vector
    return dict(**key, mean_t=t, below=below, above=above, residual2=residual, saving=saving)


def describe(data, loss):
    rows = {k: [] for k in ('development', 'scores', 'rare', 'bins', 'clip', 'cells',
                            'contrasts', 'bin_cells', 'clip_cells')}
    for i, j, r in np.ndindex(6, 4, 2):
        q = data['thresholds'][i, j, r]
        rows['development'].append(dict(**cell(i, j), reference=REFS[r], weight=data['weight'][i, j, r],
                                         q20=q[0], q40=q[1], q60=q[2], q80=q[3]))
    nr = data['nrare'][:, :, None, :]
    rare_share = panels(nr)/150
    raw_rare = counts(nr)
    rare = panels(data['rare_losses'])
    stats = panels(data['bins'])/150
    observed = counts(data['bins'][..., 0])
    clip = panels(data['clip'])
    for h, panel in enumerate(PANELS):
        share = rare_share[h, 0, 0, 0]
        n = raw_rare[h, 0, 0, 0]
        for r, ref in enumerate(REFS):
            key = dict(panel=panel, reference=ref)
            l = loss[h, :, :, r]
            means = l.mean((0, 1))
            rare_sum = rare[h, :, :, r].mean((0, 1))
            for k, model in enumerate(MODELS):
                rows['scores'].append(dict(**key, model=model, nll=means[k], ppl=np.exp(means[k])))
                rows['rare'].append(dict(**key, model=model, count_per_fit=n, share=share,
                                         rare_nll=ratio(rare_sum[k], share),
                                         common_nll=ratio(means[k]-rare_sum[k], 1-share),
                                         rare_contribution=rare_sum[k]))
            for i, j in np.ndindex(6, 4):
                loc = dict(**key, **cell(i, j))
                rows['cells'].append(dict(**loc, **dict(zip(MODELS, l[i, j]))))
                for name, value in zip(CONTRASTS, differences(l[i, j])):
                    rows['contrasts'].append(dict(**loc, contrast=name, saving=value))
            for a, candidate in enumerate(CANDIDATES):
                info = dict(**key, candidate=candidate)
                b = stats[h, :, :, r, a]
                num = observed[h, :, :, r, a]
                z = clip[h, :, :, r, a]
                gains = l[..., 7+a]-l[..., 5+a]
                rows['clip'].append(clip_record(info, z.mean((0, 1)), gains.mean()))
                for k in range(5):
                    rows['bins'].append(bin_record(info, k, b[:, :, k].mean((0, 1)), num[:, :, k].sum()))
                for i, j in np.ndindex(6, 4):
                    loc = dict(**info, **cell(i, j))
                    rows['clip_cells'].append(clip_record(loc, z[i, j], gains[i, j]))
                    for k in range(5):
                        rows['bin_cells'].append(bin_record(loc, k, b[i, j, k], num[i, j, k]))
    for key, table in rows.items():
        save(key, table)


def intervals(delta, draws=200000):
    """Resample each axis once per draw. Use its full product for all ten tests."""
    assert delta.shape == (2, 5, 6, 4)
    rng = np.random.Generator(np.random.PCG64(49411))

    def weights(k):
        ix = rng.integers(k, size=(draws, k)) + k*np.arange(draws)[:, None]
        return np.bincount(ix.ravel(), minlength=k*draws).reshape(draws, k)

    s, o = weights(6), weights(4)
    values = np.einsum('ki,paij,kj->kpa', s, delta, o) / 24
    return np.quantile(values, [.025/10, 1-.025/10], axis=0)


def decision(delta, lo):
    starts = (delta.mean(-1) > 0).all((0, 1)).sum()
    orders = (delta.mean(-2) > 0).all((0, 1)).sum()
    return dict(common_starts=starts, common_orders=orders,
                joint='pass' if (lo > 0).all() and orders == 4 and starts >= 5 else 'unresolved')


def infer(loss):
    delta = np.moveaxis(differences(loss[:, :, :, 0]), -1, 1)
    lo, hi = intervals(delta)
    verdict = decision(delta, lo)
    rows = []
    for h, panel in enumerate(PANELS):
        for k, contrast in enumerate(CONTRASTS):
            x = delta[h, k]
            rows.append(dict(panel=panel, contrast=contrast, estimate=x.mean(),
                             lo=lo[h, k], hi=hi[h, k], positive_starts=(x.mean(1) > 0).sum(),
                             positive_orders=(x.mean(0) > 0).sum(), positive_cells=(x > 0).sum(),
                             **verdict))
    save('tests', rows)


def main(data):
    check(data)
    loss = panels(data['losses'])
    describe(data, loss)
    infer(loss)


def self_test():
    import os
    import tempfile
    # Directly index full resampled grids, independent of multiplicity arithmetic.
    rng = np.random.Generator(np.random.PCG64(49411))
    s = rng.integers(6, size=(1001, 6))
    o = rng.integers(4, size=(1001, 4))
    x = rng.normal(size=(2, 5, 6, 4))
    y = x[:, :, s[:, :, None], o[:, None, :]].mean((-1, -2))
    np.testing.assert_allclose(intervals(x, 1001), np.quantile(y, [.0025, .9975], axis=2),
                               atol=1e-13, rtol=0)
    lo = np.ones((2, 5))
    x.fill(1.)
    x[0, 1, 0] = 0
    assert decision(x, lo)['joint'] == 'pass'
    assert decision(x, 0*lo)['joint'] == 'unresolved'
    x[1, 2, 1] = 0
    assert decision(x, lo)['joint'] == 'unresolved'
    x.fill(1.)
    x[0, 0, :, 1] = 0
    assert decision(x, lo)['joint'] == 'unresolved'

    data = {k: np.zeros((6, 4, *shape)) for k, shape in SHAPES.items()}
    data['weight'].fill(.5)
    data['thresholds'][...] = np.arange(1, 5)
    loss = data['losses']
    loss[...] = [6, 6, 5, 6, 6, 4, 3, 4.5, 4]
    loss[:, :, :, 1281:, :] += 2
    data['nrare'][:, :, 1281:] = 75
    data['rare_losses'][:, :, :, 1281:, :] = loss[:, :, :, 1281:, :]/2
    b = data['bins']
    b[..., 0, 0] = 150
    b[..., 0, 1] = 15
    b[..., 0, 2] = (loss[..., 7:9]-loss[..., 5:7])*150
    b[:, :, :, 1281:, :, 3, :] = b[:, :, :, 1281:, :, 0, :]
    b[:, :, :, 1281:, :, 0, :] = 0
    b[:, :, :, 1281:, :, 3, 1] = 525
    data['clip'][..., 3] = b[..., 1].sum(-1)/150
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            main(data)

            def table(key, n):
                with open(key+'.csv') as f:
                    rows = list(csv.DictReader(f))
                assert len(rows) == n
                return rows
            for key, n in [('development', 48), ('cells', 96), ('contrasts', 480),
                           ('clip_cells', 192), ('bin_cells', 960), ('clip', 8), ('scores', 36)]:
                table(key, n)
            t = table('tests', 10)
            assert all(r['joint'] == 'pass' for r in t)
            np.testing.assert_allclose([float(r['estimate']) for r in t], [3, 2, 1, 1, .5]*2)
            r = table('rare', 36)
            assert r[0]['rare_nll'] == ''
            assert float(r[18]['share']) == .25 and float(r[18]['rare_nll']) == 8
            q = table('bins', 40)
            assert float(q[20]['share']) == .5 and int(q[20]['count']) == 257*150*24
            assert float(q[23]['share']) == .5 and int(q[23]['count']) == 276*150*24
            assert q[21]['saving'] == '' and float(q[23]['saving']) == .5
        finally:
            os.chdir(cwd)
    print('Verified synthetic crossed grid resampling, joint gates, rare and bin weights, all CSVs.')


if __name__ == '__main__':
    if sys.argv[1:] == ['--self-test']:
        self_test()
    elif len(sys.argv) == 1:
        from replay import load
        main(load())
    else:
        raise SystemExit('Expected no arguments or --self-test')

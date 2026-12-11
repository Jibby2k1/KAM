"""Paired measures and bootstrap for two-candidate evidence channels."""

import numpy as np


SEEDS = (731201, 731211, 731221)
MODES = ("protected", "flash")
DRAWS = 5000
LN2 = np.log(2.)
EDGES = np.linspace(0., 1., 11)


def channel(x, y):
    """Each input is a log probability ratio A to B in nats, [seeds, cases]."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    lp, ln = -np.logaddexp(0., -x), -np.logaddexp(0., x)
    lq, lo = -np.logaddexp(0., -y), -np.logaddexp(0., y)

    def entropy(a, b):
        return -(np.exp(a)*a + np.exp(b)*b) / LN2

    def logmean(a, b):
        return np.logaddexp(a, b) - LN2

    lr, le = logmean(lp, lo), logmean(ln, lq)
    info = entropy(logmean(lp, lq), logmean(ln, lo)) - (entropy(lp, ln) + entropy(lq, lo))/2
    floor = 1. - entropy(lr, le)
    gain = 1. + (lp + lo)/(2*LN2)
    reversed_gain = 1. + (lq + ln)/(2*LN2)
    ceiling = 1. + lr/LN2
    penalty = ceiling - gain
    gap = info - floor
    assert np.allclose(gain-reversed_gain, (x-y)/(2*LN2), rtol=1.e-12, atol=1.e-12)
    assert all(np.min(a) >= -1.e-12 for a in (floor, penalty, gap, 1.-info))
    assert np.all(np.isfinite([gain, reversed_gain, ceiling, floor, penalty, gap]))
    # Roundoff at exact equality can put entropy differences below zero by 1 ulp.
    return dict(r=np.exp(lr), I=np.clip(info, 0., 1.), G=gain, reversed_G=reversed_gain,
                bias_penalty=np.maximum(0., penalty), gain_ceiling=ceiling,
                information_floor=np.maximum(0., floor), information_gap=np.maximum(0., gap))


def channel_grid(dataset, rows, layout):
    def matrix(extract):
        return np.array([[extract(r) for r in seed] for seed in rows], dtype=np.float64)

    if dataset == "bls":
        out = {}
        for arm in ("native", "sham", "swap"):
            x = matrix(lambda r: r["Earlier estimate"][layout][arm])
            y = matrix(lambda r: -r["Revised estimate"][layout][arm])
            out[arm] = channel(x, y)
        return out
    assert dataset == "sportsett"

    def margin(arm):
        return matrix(lambda r: r[layout][arm]["previous_nll"] - r[layout][arm]["current_nll"])

    native = margin("full")
    return {"native_swap": channel(native, margin("swap")),
            "native_sham": channel(native, margin("sham"))}


def bootstrap_weights(groups, n, seed):
    """One shared resampling matrix preserves every within-case pairing."""
    assert sorted(i for group in groups for i in group) == list(range(n)) and all(groups)
    g = len(groups)
    membership = np.zeros((g, n), dtype=float)
    for j, group in enumerate(groups):
        membership[j, group] = 1.
    rng = np.random.Generator(np.random.PCG64(seed))
    count = rng.multinomial(g, np.full(g, 1./g), size=DRAWS)
    weights = count @ membership
    return weights / weights.sum(axis=1, keepdims=True)


def summary(scores, weights, *, phase=False):
    names = list(scores)
    a = np.stack(list(scores.values()), axis=2)
    assert a.shape == (len(SEEDS), weights.shape[1], len(names)) and np.isfinite(a).all()
    per_case = a.mean(axis=0)
    draws = weights @ per_case
    intervals = np.quantile(draws, [.025, .975], axis=0)
    out = {name: dict(mean=float(per_case[:, k].mean()), interval=intervals[:, k].tolist(),
                      seeds=a[:, :, k].mean(axis=1).tolist())
           for k, name in enumerate(names)}
    if phase:
        counts, _, _ = np.histogram2d(scores["r"].ravel(), scores["I"].ravel(), bins=(EDGES, EDGES))
        assert counts.sum() == scores["r"].size
        out["phase_counts"] = counts.astype(int).tolist()
    return out


def paired(a, b, weights):
    assert a.keys() == b.keys()
    return summary({k: a[k]-b[k] for k in a}, weights)


def analyze(dataset, archive, groups):
    bls = dataset == "bls"
    orders = ("earlier_first", "revised_first") if bls else ("current_first", "previous_first")
    seed = 634101 if bls else 634103
    n = sum(map(len, groups))
    weights = bootstrap_weights(groups, n, seed)
    cases = {}
    estimates, contrasts = {}, {}
    comparisons = (("native", "sham"), ("native", "swap"), ("sham", "swap")) if bls else (
        ("native_swap", "native_sham"),)
    for mode in MODES:
        rows = [run["scores" if bls else "modes"][mode] for run in archive]
        assert len(rows) == len(SEEDS) and all(len(r) == n for r in rows)
        estimates[mode] = {}
        for i, order in enumerate(orders):
            data = channel_grid(dataset, rows, i)
            cases[mode, order] = data
            estimates[mode][order] = {k: summary(v, weights, phase=True) for k, v in data.items()}
            for first, second in comparisons:
                contrasts[f"{mode}/{order}/{first}_minus_{second}"] = paired(
                    data[first], data[second], weights)
            if bls:
                contrasts[f"{mode}/{order}/swap_reversed_G_minus_native_G"] = summary(
                    {"G": data["swap"]["reversed_G"]-data["native"]["G"]}, weights)
        for arm in cases[mode, orders[0]]:
            contrasts[f"{mode}/{arm}/{orders[0]}_minus_{orders[1]}"] = paired(
                cases[mode, orders[0]][arm], cases[mode, orders[1]][arm], weights)
    for order in orders:
        for arm in cases["protected", order]:
            contrasts[f"{order}/{arm}/protected_minus_flash"] = paired(
                cases["protected", order][arm], cases["flash", order][arm], weights)
    return dict(examples=n, components=len(groups), component_sizes=sorted(map(len, groups), reverse=True),
                bootstrap_seed=seed, results=estimates, paired_differences=contrasts)

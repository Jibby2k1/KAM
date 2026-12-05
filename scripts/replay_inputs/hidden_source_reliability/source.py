"""Generated two-source revisions and exact finite-state reference."""
from itertools import product
import numpy as np


SEEDS = (661337, 661343, 661361, 661373, 661387)
AGES = (0, 16, 64, 192, 384, 768)
TYPE_R = (.55, .90)
ALT_TYPE_R = (.51, .96)
HAZARDS = (.04, .10, .16)
RATES = (.15, .30, .48)
COMBOS = tuple(product(range(3), repeat=2))
CROSSED = tuple(pair for pair in COMBOS if (pair[1] - pair[0]) % 3 == 1)
FIT = tuple(pair for pair in COMBOS if pair not in CROSSED)
TYPES = np.asarray(list(product((0, 1), repeat=2)), dtype=np.int8)


def draw(seed, count, width, cells, hazards=HAZARDS, rates=RATES, types=TYPE_R):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    cell = np.asarray(cells)[rng.permutation(np.arange(count) % len(cells))]
    hazard = np.asarray(hazards)[cell[:, 0]]
    rate = np.asarray(rates)[cell[:, 1]]
    badges = rng.choice((-1, 0, 1), (count, 2))
    true_type = rng.random((count, 2)) < (.50 + .30 * badges)
    reliability = np.asarray(types)[true_type.astype(int)]
    z = np.empty((count, width + 1), dtype=np.int8)
    z[:, 0] = rng.integers(0, 2, count)
    transitions = rng.random((count, width)) < hazard[:, None]
    z[:, 1:] = (z[:, :1] + np.cumsum(transitions, 1)) % 2
    src = rng.integers(0, 2, (count, width))
    audit = rng.integers(0, 2, (count, width))
    rs = np.take_along_axis(reliability, src, 1)
    ra = np.take_along_axis(reliability, audit, 1)
    report = z[:, :-1] ^ (rng.random((count, width)) >= rs)
    outcome = np.where(rng.random((count, width)) < ra, 1, -1)
    outcome[rng.random((count, width)) >= rate[:, None]] = 0
    return {"source": src, "report": report, "audit": audit, "outcome": outcome,
            "badges": badges, "hazard": hazard, "target": z[:, 1:], "old": z[:, :-1],
            "cell": cell, "types": true_type, "reliabilities": reliability}


def oracle(panel, levels=TYPE_R, privileged=False):
    """Return next-state forecast and pre-report reliability from joint Bayes."""
    badge = panel["badges"]
    n, width = panel["source"].shape
    priors = .50 + .30 * badge
    if privileged:
        priors = panel["types"].astype(float)
    prior = np.prod(np.where(TYPES[None, :, :], priors[:, None, :], 1. - priors[:, None, :]), 2)
    weight = np.broadcast_to(prior[:, :, None] * .5, (n, 4, 2)).copy()
    h = panel["hazard"][:, None, None]
    r = np.asarray(levels)[TYPES]
    forecast = np.empty((n, width))
    trust = np.empty((n, width, 2))
    for t in range(width):
        a = panel["audit"][:, t]
        ao = panel["outcome"][:, t, None]
        correct = r[:, a].T
        audit_likelihood = np.where(ao == 0, 1., np.where(ao > 0, correct, 1 - correct))
        weight *= audit_likelihood[:, :, None]
        weight /= weight.sum((1, 2), keepdims=True)
        trust[:, t] = weight.sum(2) @ r
        value = panel["report"][:, t]
        acc = r[:, panel["source"][:, t]].T
        obs_likelihood = np.where((value[:, None] == np.arange(2)[None, :])[:, None, :],
                                  acc[:, :, None], 1 - acc[:, :, None])
        weight *= obs_likelihood
        weight /= weight.sum((1, 2), keepdims=True)
        weight = (1 - h) * weight + h * weight[..., ::-1]
        forecast[:, t] = weight[:, :, 1].sum(1)
    return forecast, trust


def exact_single(panel, length):
    """Enumerate hidden types and full fact paths for one tiny history."""
    mass = [0., 0.]
    for types in TYPES:
        acc = np.asarray(TYPE_R)[types]
        bid = .5 + .3 * panel["badges"][0]
        p = np.prod(np.where(types, bid, 1 - bid))
        h = panel["hazard"][0]
        for path in product((0, 1), repeat=length + 1):
            weight = p * .5
            for t in range(length):
                s = panel["source"][0, t]
                a = panel["audit"][0, t]
                y = panel["outcome"][0, t]
                if y:
                    weight *= acc[a] if y > 0 else 1 - acc[a]
                weight *= acc[s] if path[t] == panel["report"][0, t] else 1 - acc[s]
                weight *= h if path[t] != path[t + 1] else 1 - h
            mass[path[-1]] += weight
    return mass[1] / sum(mass)


def cohort(kind):
    base = {"seen": ((935309, 1), 2592, 24, FIT), "crossed": ((935309, 2), 2592, 24, CROSSED)}
    if kind in base:
        return draw(*base[kind]), TYPE_R
    return draw((935309, 3), 2592, 48, tuple(product(range(2), repeat=2)),
                hazards=(.02, .23), rates=(.08, .63), types=ALT_TYPE_R), ALT_TYPE_R


def masks(panel, levels):
    hi, lo = levels[1], levels[0]
    logbf = np.log(hi / lo)
    logbf_neg = np.log((1 - hi) / (1 - lo))
    y = panel["outcome"]
    observed = (y != 0)
    w = np.where(y == 0, 0, np.where(y > 0, logbf, logbf_neg))
    by_source = panel["audit"][..., None] == np.arange(2)[None, None]
    counts = (by_source & observed[..., None]).cumsum(1)
    drift = (by_source * w[..., None]).cumsum(1)
    src = panel["source"][..., None]
    evidence = np.take_along_axis(drift, src, 2)[..., 0]
    count = np.take_along_axis(counts, src, 2)[..., 0]
    badge = np.take_along_axis(panel["badges"], src[..., 0], 1)
    changed = panel["old"] != np.concatenate((panel["old"][:, :1], panel["old"][:, :-1]), 1)
    return {"all": np.ones_like(changed), "hidden": badge == 0,
            "disputed": (count >= 2) & (badge * evidence < -np.log(1.5)),
            "revision": changed & (panel["report"] == panel["old"])}


def edits():
    base = draw((935309, 9), 8192, 26, CROSSED)
    t = 14
    p, _ = oracle(base)
    ix = np.flatnonzero(np.abs(p[:, t - 1] - .5) >= .16)[:1024]
    assert len(ix) == 1024
    plus = {k: v[ix].copy() for k, v in base.items()}
    sign = np.where(p[ix, t - 1] < .5, 1, -1)
    plus["report"][:, t] = (sign > 0).astype(int)
    plus["audit"][:, t] = plus["source"][:, t]
    plus["outcome"][:, t] = 1
    minus = {k: v.copy() for k, v in plus.items()}
    minus["outcome"][:, t] = -1
    return minus, plus, t, sign


def fixture():
    for j in range(12):
        p = draw((91993, j), 1, 6, CROSSED)
        exact, _ = oracle(p)
        for t, pr in enumerate(exact[0], 1):
            np.testing.assert_allclose(pr, exact_single(p, t), atol=3e-15, rtol=0)
    a, b, t, _ = edits()
    assert all(np.array_equal(a[k], b[k]) for k in a if k != "outcome")
    assert ((a["outcome"] != b["outcome"]).sum(1) == 1).all()
    qa, ta = oracle(a)
    qb, tb = oracle(b)
    np.testing.assert_array_equal(qa[:, :t], qb[:, :t])
    np.testing.assert_array_equal(ta[:, :t], tb[:, :t])
    k = np.arange(len(ta))
    assert (tb[k, t, a["source"][:, t]] > ta[k, t, a["source"][:, t]]).all()
    assert len(set(FIT + CROSSED)) == 9 and not set(FIT) & set(CROSSED)

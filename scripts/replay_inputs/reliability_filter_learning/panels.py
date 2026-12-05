"""Paired revision histories and exact conditional prediction."""
import numpy as np


HAZARDS = (.04, .10, .16)
PROFILES = ((.5, .59, .79), (.5, .68, .87), (.5, .76, .94))
ALL = tuple((i, j) for i in range(3) for j in range(3))
CROSSED = tuple((i, j) for i, j in ALL if (j - i) % 3 == 1)
FIT = tuple(c for c in ALL if c not in CROSSED)
SHIFT_HAZARDS = (.02, .23)
SHIFT_PROFILES = ((.5, .55, .98), (.55, .82, .98))
SHIFT = tuple((i, j) for i in range(2) for j in range(2))
AGES = (0, 16, 64, 128, 256, 512)
SEEDS = (83113, 83117, 83131, 83137, 83143)


def draw(seed, rows, width, cells, hazards=HAZARDS, profiles=PROFILES):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    assigned = np.asarray(cells)[rng.permutation(np.arange(rows) % len(cells))]
    h = np.asarray(hazards)[assigned[:, 0]]
    levels = np.asarray(profiles)[assigned[:, 1]]
    r = np.take_along_axis(levels, rng.choice(3, size=(rows, width), p=(.2, .35, .45)), axis=1)
    z = np.empty((rows, width + 1), dtype=np.int8)
    z[:, 0] = rng.integers(0, 2, size=rows)
    changes = rng.random((rows, width)) < h[:, None]
    z[:, 1:] = (np.cumsum(changes, axis=1) + z[:, :1]) % 2
    y = z[:, :-1] ^ (rng.random((rows, width)) >= r)
    return {"h": h, "r": r, "y": y, "z": z[:, 1:], "cell": assigned, "latent": z}


def predict_oracle(panel):
    h, r, y = (panel[k] for k in ("h", "r", "y"))
    carry = np.full(len(h), .5)
    out = np.empty_like(r)
    for t in range(r.shape[1]):
        report_weight = np.where(y[:, t] == 1, r[:, t], 1 - r[:, t])
        pos = carry * report_weight
        posterior = pos / (pos + (1 - carry) * (1 - report_weight))
        carry = h + (1 - 2 * h) * posterior
        out[:, t] = carry
    return out


def select_contradictions():
    base = draw((670519, 42), 4096, 28, CROSSED)
    prior = predict_oracle(base)
    find = (np.abs(prior[:, 4:23] - .5) >= .23).any(axis=1)
    candidates = np.flatnonzero(find)
    position = (np.abs(prior[candidates, 4:23] - .5) >= .23).argmax(1) + 5
    assert len(position) >= 1024
    kept = candidates[:1024]
    t = position[:1024]
    rows = np.arange(len(t))
    positive = prior[kept, t - 1] < .5
    neutral = {k: a[kept].copy() for k, a in base.items()}
    strong = {k: a.copy() for k, a in neutral.items()}
    for p, r in ((neutral, .50), (strong, .90)):
        p["y"][rows, t] = positive
        p["r"][rows, t] = r
    return neutral, strong, t, np.where(positive, 1., -1.)


def fixture():
    from oracle_fixture import filter_prefix
    panel = draw((51213, 1), 90, 12, FIT)
    direct = predict_oracle(panel)
    for h in HAZARDS:
        target = panel["h"] == h
        f = filter_prefix(panel["y"][target], panel["r"][target], h)
        np.testing.assert_allclose(direct[target], h + (1 - 2 * h) * f, atol=2e-15, rtol=0)
    a, b, t, sign = select_contradictions()
    assert np.array_equal(a["y"], b["y"]) and np.array_equal(a["h"], b["h"])
    assert np.all((a["r"] != b["r"]).sum(1) == 1)
    rows = np.arange(len(t))
    assert ((predict_oracle(b)[rows, t] - predict_oracle(a)[rows, t]) * sign > 0).all()
    assert not set(FIT) & set(CROSSED) and set(FIT + CROSSED) == set(ALL)

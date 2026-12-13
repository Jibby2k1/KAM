"""Development-only inverse-temperature follow-up. Returns additive logit shifts."""
import numpy as np
import torch as t
import partition
from calibration import forward


def features(device):
    count = np.load("freq.npy", allow_pickle=False)
    assert count.shape == (2046,) and count.sum() == 4915200 and count.min() >= 0
    bins = t.tensor(np.digitize(count, [1, 10, 100, 1000]), device=device)
    sham = np.zeros(len(count), dtype=bool)
    ids = np.random.Generator(np.random.PCG64(48617)).choice(2046, 208, replace=False)
    sham[ids] = True
    assert sham.sum() == (count < 10).sum() == 208
    high = float(count.max()) + 1.
    rarity = np.log(high / (count + 1.)) / np.log(high)
    return bins, t.tensor(sham, device=device), t.tensor(rarity, device=device)


def continuous(weights, feature, target):
    # For a feature f the tilted mean equals sum(p*f*exp(v*f))/sum(p*exp(v*f)).
    # Reuse base probabilities across all bisection steps.
    def mass(v):
        w = (feature * v).exp()
        sums = weights @ t.stack((w, feature * w), dim=1)
        return (sums[:, 1] / sums[:, 0]).mean().item()

    lo, hi = -10., 10.
    if mass(lo) >= target:
        hi = lo
    elif mass(hi) <= target:
        lo = hi
    else:
        for _ in range(40):
            mid = (lo + hi) / 2
            if mass(mid) < target:
                lo = mid
            else:
                hi = mid
    v = (lo + hi) / 2
    return np.array([v, target, mass(0.), mass(v)])


@t.no_grad()
def fit(m, probe, dev, beta):
    """Offsets ordered B R S F. R/S/F diagnostics give coefficient, empirical
    feature mean, predicted mean before and predicted mean after calibration.
    """
    words, marks = dev
    bins, sham, rarity = features(words.device)
    ix = [t.where(bins == i)[0] for i in range(5)]
    groups = [t.where(mask)[0] for mask in (sham, ~sham)]
    y = words[:, 1:]
    r, s = [], []
    prob = t.empty((y.numel(), bins.numel()), device=words.device, dtype=t.float64)
    start = 0
    for w, a in zip(words.split(64), marks.split(64)):
        z = (forward(m, probe, w, a)[1] * beta).double()
        u = partition.binary(partition.sums(z, ix))
        r.append(u[:, :, 1] - u[:, :, 0])
        pos, neg = [z.index_select(-1, g).logsumexp(-1) for g in groups]
        s.append(pos - neg)
        batch = z.flatten(0, 1)
        prob[start:start + len(batch)] = batch.softmax(-1)
        start += len(batch)
    assert start == y.numel()
    diag = np.stack([
        partition.fit(t.cat(r), bins[y] < 2),
        partition.fit(t.cat(s), sham[y]),
        continuous(prob, rarity, rarity[y].mean().item()),
    ])
    assert np.isfinite(diag).all()
    out = t.stack((t.zeros_like(rarity), (bins < 2).double() * float(diag[0, 0]),
                   sham.double() * float(diag[1, 0]), rarity * float(diag[2, 0])))
    return out, diag

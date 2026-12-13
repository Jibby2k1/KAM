"""Fixed global inverse temperature chosen on development tokens only."""
import numpy as np
import torch as t
from torch.nn import functional as F
from base import first, gate, inp, last, pooled, target

def forward(m, probe, w, a):
    h = first(m, w[:, :-1], a, inp(a, a, "L"))
    pred = probe(h).squeeze(-1)
    return h, last(m, gate(m, h, pred, a, a, "L"))

def loss(z, y):
    return F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)

@t.no_grad()
def solve(z, y):
    """Solve the convex dev cross entropy in [0.5,2], closest endpoint if monotone."""
    true = z.gather(-1, y[..., None]).squeeze(-1)
    def gradient(beta):
        # Bound temporary memory independently of dev length.
        expected = t.cat([((q * beta).softmax(-1) * q).sum(-1) for q in z.split(128)])
        return (expected - true).double().mean().item()
    def cost(beta):
        return t.cat([loss(q * beta, v) for q, v in zip(z.split(128), y.split(128))]).double().mean().item()
    lo, hi = .5, 2.
    left, right = gradient(lo), gradient(hi)
    if left == right == 0:
        beta = 1.
    elif left >= 0:
        beta = lo
    elif right <= 0:
        beta = hi
    else:
        for _ in range(12):
            mid = (lo + hi) / 2
            if gradient(mid) < 0:
                lo = mid
            else:
                hi = mid
        beta = (lo + hi) / 2
    diagnostics = np.array([beta, cost(1.), cost(beta), gradient(beta), left, right])
    assert np.isfinite(diagnostics).all() and diagnostics[2] <= diagnostics[1] + 2e-6
    return diagnostics

def fit(m, probe, dev):
    w, a = dev
    z = t.cat([forward(m, probe, u, v)[1] for u, v in zip(w.split(64), a.split(64))])
    return solve(z, w[:, 1:])

def group(z, y, pred, b, plain, correct):
    # Keep original L reduction, axis order and 32-window groups.
    v = t.stack([loss(z, y), correct, F.binary_cross_entropy_with_logits(
        pred, b.float(), reduction='none'), (pred > 0) == b], -1)
    v = t.cat([v, loss(plain, y)[..., None]], -1)
    return v.double().reshape(2, -1, v.shape[-1]).sum(1)

def stats(z, y, beta):
    def distribution(q):
        lp = q.log_softmax(-1)
        log_peak = lp.amax(-1)
        return -(lp.exp() * lp).sum(-1), log_peak.exp(), -log_peak
    ent, peak, npeak = distribution(z)
    rms = (z - z.mean(-1, keepdim=True)).square().mean(-1).sqrt()
    gap = z.amax(-1) - z.gather(-1, y[..., None]).squeeze(-1)
    # NLL = negative log peak + gap. Scaled NLL uses beta times this gap.
    return t.stack([ent, rms, peak, npeak, gap, *distribution(z * beta)], -1).double().mean(1)

@t.no_grad()
def evaluate(m, probe, panels, dev):
    """Per-panel raw and scaled group sums plus ungrouped per-window descriptors."""
    diag = fit(m, probe, dev)
    beta = float(diag[0])
    result = {"scale": np.array(beta), "dev": diag}
    for i, (words, flags) in enumerate(panels):
        assert len(words) == len(flags) and len(words) % 64 == 0
        raw, scaled, moments = [], [], []
        for w, a in zip(words.split(64), flags.split(64)):
            h, z = forward(m, probe, w, a)
            plain = last(m, h)
            if not raw:
                ref = pooled(m, w[:, :-1], a.long() * 2, 5, inp(a, a, "L"))
                t.testing.assert_close(plain, ref, rtol=0, atol=0)
            y = w[:, 1:]
            pred = probe(h).squeeze(-1)
            b = target(a, a, a, "L")
            # Positive scaling preserves ranking. Reuse raw argmax to avoid rounded ties.
            correct = z.argmax(-1) == y
            raw.append(group(z, y, pred, b, plain, correct))
            scaled.append(group(z * beta, y, pred, b, plain * beta, correct))
            moments.append(stats(z, y, beta))
        for name, rows in (("eval", raw), ("cal", scaled), ("stats", moments)):
            result[f"{name}_{i}"] = t.cat(rows).cpu().numpy()
    assert all(np.isfinite(a).all() for a in result.values())
    return result

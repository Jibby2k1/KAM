"""Exact token-law information of a frozen gate, conditional on each unlabeled prefix.

evaluate(panel, data, params) returns (metrics, probs, errors). For arm in fit.FITTED,
metrics[arm] holds float64 vectors fisher, complete, mi, negative. Ineligible rows
are zero and must be excluded from averages. probs maps fitted arms and projected
to full vocabulary laws including the deterministic-support fallback. errors are
Python float maxima. No field containing an observed token or a hit is consulted.
"""
import torch
import matched_gate as fit
from token_law import scatter
from projection_core import project

ARMS = fit.FITTED
KEYS = ("fisher", "complete", "mi", "negative")
TOL = 1e-10


def _entropy(x):
    return torch.special.entr(x) + torch.special.entr(1-x)


def _design(data, params):
    assert params["version"] == fit.VERSION and tuple(params["features"]) == fit.FEATURES
    assert params["clip"] == fit.CAP and tuple(params["knots"]) == fit.KNOTS
    z = data["z"].double()
    x = data["x"].double()
    knots = z.new_tensor(fit.KNOTS)
    d = torch.column_stack((z, (z[:, None] - knots).clamp_min(0.), x))
    stats = params["stats"]
    d = (d - z.new_tensor(stats["mean"])) / z.new_tensor(stats["scale"])
    return torch.column_stack((torch.ones_like(z), d[:, :7], d[:, 13:]))


def _moments(q, hi, g, support, i, j, ok, name, b, errors):
    """Aggregate only on S. Off S the high-component posterior is identically zero."""
    n = len(q)
    def pool(v):
        return scatter(v, i, n)
    def check(key, residual):
        errors[name + "_" + key] = torch.where(ok, residual.abs(), 0.).max()

    qi = q[i, j]
    # Zero-probability cells make no contribution, including on degenerate rows.
    raw = (g[i] * hi[i, j]) / torch.where(qi > 0, qi, 1.)
    r = raw.clamp(0., 1.)
    check("posterior_bounds", pool((raw-r).abs()))
    c = g * (1-g)
    v = r * (1-r)
    outside = (q * ~support).sum(1)
    fisher = pool(qi * (r - g[i]).square()) + outside * g.square()
    mi = _entropy(g) - pool(qi * _entropy(r))
    neg = pool(qi * (v > c[i]))
    check("posterior_mean", pool(qi * r) - g)
    check("total_variance", fisher + pool(qi * v) - c)
    check("mi_nonnegative", (-mi).clamp_min(0.))
    if name == "free":
        check("fisher_closed", fisher - c)
        check("mi_closed", mi - _entropy(g))
        check("negative_closed", neg)
    if name == "lower":
        m = b + (1-b) * g
        t = (g / torch.where(ok, m, 1.)).clamp(0., 1.)
        closed = torch.where(t * (1-t) > c, m, 0.)
        # Identical support posteriors can straddle a strict boundary by roundoff.
        # Compare cell sums away from such ties. At ties use the scalar expression.
        check("negative_closed", torch.where((t * (1-t)-c).abs() > 1e-13, neg - closed, 0.))
        neg = closed
        check("fisher_closed", fisher - g * t * (1-m))
        check("mi_closed", mi - (_entropy(g) - m * _entropy(t)))
    return {key: torch.where(ok, val, 0.) for key, val in zip(
        KEYS, (fisher, c, mi.clamp_min(0.), neg))}


@torch.no_grad()
def evaluate(panel, data, params):
    """Compute all four own-model expectations, then project the trained free reader once."""
    p, stock, raw = panel.native_dist, panel.stock_dist, panel.raw
    S, ok, d = data["support"], data["valid"], data["conditional"]
    assert raw.shape == p.shape == S.shape == d.shape == stock.shape
    assert all(t.dtype == torch.float64 for t in (p, stock, raw, d, panel.alpha))
    assert torch.equal(raw > 0, S) and torch.equal(ok, S.any(1) & (~S).any(1))
    assert ((panel.alpha[ok] > 0) & (panel.alpha[ok] < 1)).all()
    i, j = panel.row, panel.token
    b = (p * S).sum(1)
    bo = (p * ~S).sum(1)
    h, k = d * S, d * ~S
    X = _design(data, params)
    offset = torch.logit(torch.where(ok, panel.alpha, .5))
    probs, metrics, errors = {}, {}, {}
    errors["raw_mass"] = (raw.sum(1) - S.any(1).double()).abs().max()
    errors["native_mass"] = (b + bo - 1).abs().max()
    errors["stock_law"] = (((1-panel.alpha[:, None])*p + panel.alpha[:, None]*raw) - stock).abs().sum(1).max()
    for arm in ARMS:
        head = params["heads"][arm]
        assert head["strength"] in fit.GRID and len(head["beta"]) == 14
        change = head["strength"] * (X @ X.new_tensor(head["beta"])).clamp(-fit.CAP, fit.CAP)
        t = (data["z"] if arm == "free" else offset) + change
        g, gc = t.sigmoid(), (-t).sigmoid()
        if arm == "free":
            lo, hi = k, h
        elif arm == "lower":
            lo, hi = b[:, None]*h + bo[:, None]*k, h
        else:
            lo, hi = p, (h if arm == "convex" else raw)
        q = gc[:, None]*lo + g[:, None]*hi
        fallback = d if arm in ("free", "lower") else stock
        q = torch.where(ok[:, None], q, fallback)
        metrics[arm] = _moments(q, hi, g, S, i, j, ok, arm, b, errors)
        probs[arm] = q
    projected, _, _, feasible, root = project(p, probs["free"], S, i, j, ok)
    probs["projected"] = projected
    for name, law in probs.items():
        errors[name + "_normalization"] = (law.sum(1)-1).abs().max()
        errors[name + "_nonnegative"] = (-law.amin()).clamp_min(0.)
    # One transfer for the batch of scalar residuals.
    errors = dict(zip(errors, torch.stack(list(errors.values())).cpu().tolist()))
    errors.update(projection_feasible=feasible, projection_root=root)
    assert all(value < TOL for value in errors.values()), errors
    return metrics, probs, errors

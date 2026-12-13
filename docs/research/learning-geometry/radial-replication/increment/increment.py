"""Development-fitted probability mixtures and projection diagnostics."""
import numpy as np
import torch
from calibration import forward
from projection import project, audit_projection

LOSS_COLUMNS = ("C", "D", "B", "dot", "radial", "Pdot", "Pradial", "Qdot", "Qradial")
CLIP_COLUMNS = ("t", "left", "right", "residual2")
BIN_COLUMNS = ("n", "sum_residual2", "sum_log_saving")


def _weight(c, d):
    """Maximize expected development log probability via its decreasing slope."""
    if not (np.isfinite(c).all() and np.isfinite(d).all() and (c > 0).all() and (d > 0).all()):
        raise ValueError("Development target probabilities must be finite and positive")
    delta = d - c
    def slope(a):
        return np.mean(delta / ((1 - a)*c + a*d), dtype=np.float64)
    if slope(0.) <= 0.:
        return 0.
    if slope(1.) >= 0.:
        return 1.
    lo, hi = 0., 1.
    for _ in range(56):
        mid = (lo + hi) / 2
        if slope(mid) > 0.:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _chunks(panel):
    w, a = panel
    if a.shape != w[:, :-1].shape or not len(w):
        raise ValueError("Expected a non-empty panel and one mask per prefix")
    return zip(w.split(32), a.split(32))


def _counts(counts, w):
    x = w[:, :-1]
    two = counts.lookup(x, torch.zeros_like(x[:, 0])).double()
    one = counts.data["base"][0, x].double()
    return tuple(p / p.sum(-1, keepdim=True) for p in (two, one))


def _forecast(model, w, a):
    m, probe, beta = model
    return (forward(m, probe, w, a)[1].double() * float(beta)).softmax(-1)


def _select(p, w):
    return p.gather(-1, w[:, 1:, None]).squeeze(-1)


def _development_weights(anchor, counts, dev):
    rows = []
    for w, a in _chunks(dev):
        c, u = _counts(counts, w)
        d = _forecast(anchor, w, a)
        rows.append(torch.stack([_select(p, w) for p in (c, u, d)], -1).reshape(-1, 3))
    c, u, d = torch.cat(rows).cpu().numpy().T
    return np.array([_weight(c, d), _weight(u, d)], dtype=np.float64)


def _mixtures(c, d, dot, radial, weight):
    """No targets enter the construction or geometry checks."""
    b = (1. - weight)*c + weight*d
    sham = (1. - weight)*c + (0.5*weight)*(d + d)
    same = project(c, d, sham, b)
    audit_projection(c, d, sham, b, same)
    if not torch.equal(sham, b) or not torch.allclose(same[0], b, rtol=1e-11, atol=1e-12):
        raise AssertionError("Duplicate anchor changed the prediction")
    projected, candidates, geometry = [], [], []
    for x in (dot, radial):
        p = (1. - weight)*c + (0.5*weight)*(d + x)
        result = project(c, d, p, b)
        audit_projection(c, d, p, b, result)
        q, t, raw, residual2 = result
        candidates.append(p)
        projected.append(q)
        geometry.append(torch.stack([t, (raw < 0).double(), (raw > 1).double(), residual2], -1))
    return (c, d, b, dot, radial, *candidates, *projected), torch.stack(geometry, -2)


def _forecasts(models, w, a):
    forecasts = tuple(_forecast(m, w, a) for m in models)
    valid = torch.stack([((p > 0).all() & ((p.sum(-1) - 1).abs() < 1e-11).all())
                         for p in forecasts])
    if not valid.all().item():
        raise ValueError("Invalid calibrated neural distribution")
    return forecasts


def _thresholds(models, counts, dev, weights):
    distances = [[], []]
    for w, a in _chunks(dev):
        f = _forecasts(models, w, a)
        for k, c in enumerate(_counts(counts, w)):
            geom = _mixtures(c, *f, weights[k])[1]
            distances[k].append(geom[..., 3].reshape(-1))
    return np.stack([np.quantile(torch.cat(rows).cpu().numpy(), [.2, .4, .6, .8],
                                 method="linear") for rows in distances])


def _score_chunk(c, forecasts, weight, thresholds, w, rare):
    probs, geom = _mixtures(c, *forecasts, weight)
    # Read the target only after validating both candidates and both projections.
    bins = (geom[..., 3, None] > thresholds).sum(-1)
    indicator = (bins[..., None] == torch.arange(5, device=w.device)).double()
    nll = -torch.stack([_select(p, w) for p in probs], -1).log()
    saving = nll[..., 7:9] - nll[..., 5:7]
    sums = torch.stack([indicator.sum(1), (indicator*geom[..., 3, None]).sum(1),
                        (indicator*saving[..., None]).sum(1)], -1)
    # Use the same contiguous reduction order for all columns to preserve exact ties.
    columns = nll.transpose(1, 2).contiguous()
    return (columns.mean(-1), (columns * rare[w[:, 1:]][:, None, :]).mean(-1), sums, geom.mean(1))


@torch.no_grad()
def evaluate_increment(models, counts, dev, panels, rare):
    """Return arrays in input panel order. Reference order is two then one token."""
    if len(models) != 3 or rare.ndim != 1 or rare.dtype != torch.bool:
        raise ValueError("Expected three models and a vocabulary-sized Boolean marker")
    weights = _development_weights(models[0], counts, dev)
    thresholds = _thresholds(models, counts, dev, weights)
    boundaries = torch.as_tensor(thresholds, device=rare.device, dtype=torch.float64)
    out = dict(weight=weights, thresholds=thresholds)
    names = ("losses", "rare_losses", "bins", "clip")
    batches = [[], []]
    nr = []
    for panel in panels:
        for w, a in _chunks(panel):
            forecasts = _forecasts(models, w, a)
            for k, c in enumerate(_counts(counts, w)):
                batches[k].append(_score_chunk(c, forecasts, weights[k], boundaries[k], w, rare))
            nr.append(rare[w[:, 1:]].sum(1))
    out["nrare"] = torch.cat(nr).cpu().numpy()
    for i, name in enumerate(names):
        out[name] = torch.stack([torch.cat([r[i] for r in rows]) for rows in batches]).cpu().numpy()
    if not all(np.isfinite(x).all() for x in out.values()):
        raise ArithmeticError("Nonfinite diagnostic")
    n = panels[0][0].shape[1] - 1
    losses = out["losses"]
    totals = out["bins"].sum(axis=3)
    np.testing.assert_equal(totals[..., 0], np.full_like(totals[..., 0], n))
    np.testing.assert_allclose(totals[..., 1] / n, out["clip"][..., 3], atol=1e-12, rtol=1e-11)
    np.testing.assert_allclose(totals[..., 2] / n, losses[..., 7:9] - losses[..., 5:7],
                               atol=1e-12, rtol=1e-11)
    for k in np.flatnonzero(weights == 0):
        for j in (2, 5, 6, 7, 8):
            np.testing.assert_array_equal(losses[k, :, 0], losses[k, :, j])
    return out

"""Matched 14-coefficient gates on frozen prefix tapes. No fitting at prediction time."""
import hashlib
import numpy as np
from scipy.special import expit, logit

FITTED = ("free", "lower", "convex", "raw")
ARMS = ("native", "stock", "combined", *FITTED)
FEATURES = ("native_odds", "log_width", "native_entropy", "learned_entropy",
            "conditional_tv", "outside_entropy")
# Keep 19 statistics in the legacy order for audits. Only the first six hinges enter.
KNOTS = (-3., -1.5, -.5, .5, 1.5, 3., -5., -2.25, -1., 1., 2.25, 5.)
GRID = (0., .25, .5, .75, 1.)
STARTS = (0., -1., 1., -3., 3.)
RIDGE, CAP = 2e-4, 8.
GRAD_TOL, EIG_TOL = 1e-10, 1e-8
MAX_STEPS = 120
VERSION = "mixture-fit-v1"
FIELDS = ("z", "x", "s", "b", "a0", "p", "h", "k", "stock", "copy", "valid", "hit")


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _read(rows):
    r = {k: np.asarray(rows[k], dtype=np.float64) for k in FIELDS}
    n = len(r["z"])
    _check(n > 0, "empty tape")
    for k, v in r.items():
        _check(v.shape == ((n, 6) if k == "x" else (n,)) and np.isfinite(v).all(), k)
        if k not in ("z", "x"):
            _check((v >= 0).all() and (v <= 1 + 1e-12).all(), "probability range " + k)
    for k in ("valid", "hit"):
        _check(np.array_equal(r[k], r[k].astype(bool)), "nonbinary " + k)
        r[k] = r[k].astype(bool)
    ok, hit = r["valid"], r["hit"]
    b, s, a = r["b"], r["s"], r["a0"]
    _check(((a[ok] > 0) & (a[ok] < 1)).all(), "interior copy share required")
    _check((r["stock"] > 0).all() and (r["p"] > 0).all(), "zero token probability")
    for key, mask in (("h", hit), ("k", ~hit), ("copy", hit)):
        _check(np.array_equal((r[key] > 0)[ok], mask[ok]), "target support " + key)
    _check(np.all((r["h"] + r["k"] > 0) & (r["h"] * r["k"] == 0)), "conditional support")
    np.testing.assert_allclose(expit(r["z"][ok]), s[ok], atol=2e-12, rtol=0)
    np.testing.assert_allclose(expit(r["x"][ok, 0]), b[ok], atol=2e-12, rtol=0)
    np.testing.assert_allclose(s[~ok], hit[~ok].astype(float), atol=2e-12, rtol=0)
    np.testing.assert_allclose(s[ok], (b + a * (1-b))[ok], atol=2e-12, rtol=0)
    raw = (1-a) * r["p"] + a * r["copy"]
    np.testing.assert_allclose(r["stock"][ok], raw[ok], atol=2e-12, rtol=0)
    return r


def _raw(r):
    z = r["z"]
    return np.column_stack((z, np.maximum(z[:, None] - KNOTS, 0.), r["x"]))


def _design(r, stats):
    d = (_raw(r) - stats["mean"]) / stats["scale"]
    return np.column_stack((np.ones(len(d)), d[:, :7], d[:, 13:]))


def _lines(r, arm):
    """For an eligible row the target law is (1-gate)*lo + gate*hi."""
    h, k = r["h"], r["k"]
    if arm == "free":
        return r["z"], k, h
    base = logit(r["a0"])
    if arm == "lower":
        # Outside probability comes from the original separately summed complement.
        return base, r["b"] * h + expit(-r["x"][:, 0]) * k, h
    if arm == "convex":
        return base, r["p"], h
    if arm == "raw":
        return base, r["p"], r["copy"]
    raise ValueError(arm)


def _log_lines(r, arm):
    offset, lo, hi = _lines(r, arm)
    with np.errstate(divide="ignore"):
        return offset, np.log(lo), np.log(hi)


def _risk(t, log_lo, log_hi):
    # Factoring out max(0,t) keeps both log terms finite even in the tails.
    return float(np.mean(np.log1p(np.exp(-np.abs(t))) -
                         np.logaddexp(log_lo - np.maximum(0., t), log_hi + np.minimum(0., t))))


def _derivatives(x, t, log_lo, log_hi, beta):
    gate = expit(t)
    post = expit(t + (log_hi - log_lo))
    grad = x.T @ (gate - post) / len(x) + RIDGE * beta
    curvature = gate * (1 - gate) - post * (1 - post)
    hess = (x.T * curvature) @ x / len(x) + RIDGE * np.eye(x.shape[1])
    return grad, (hess + hess.T) / 2


def _solve(x, lines, start):
    offset, log_lo, log_hi = lines
    beta = np.zeros(x.shape[1])
    beta[0] = start

    def objective(coef, eta):
        return _risk(eta, log_lo, log_hi) + (RIDGE / 2) * (coef @ coef)

    halvings = 0
    for step in range(MAX_STEPS + 1):
        t = offset + x @ beta
        value = objective(beta, t)
        grad, hess = _derivatives(x, t, log_lo, log_hi, beta)
        eigen, vectors = np.linalg.eigh(hess)
        norm = float(abs(grad).max())
        if norm <= GRAD_TOL and eigen[0] >= -EIG_TOL:
            return dict(start=start, beta=beta.tolist(), steps=step, halvings=halvings,
                        gradient_inf=norm, min_eigenvalue=float(eigen[0]),
                        objective=float(value), token_loss=_risk(t, log_lo, log_hi))
        if step == MAX_STEPS:
            raise RuntimeError(f"unconverged start {start}, gradient {norm}, min eigen {eigen[0]}")
        # Retain exact Newton steps in positive definite regions.
        spectrum = eigen if eigen[0] > 1e-8 else np.maximum(abs(eigen), RIDGE/2)
        direction = vectors @ ((vectors.T @ grad) / spectrum)
        slope = grad @ direction
        projected = x @ direction
        for j in range(40):
            scale = 2. ** -j
            trial = beta - scale * direction
            if objective(trial, t - scale * projected) <= value - 1e-4 * scale * slope + 1e-14:
                beta = trial
                halvings += j
                break
        else:
            raise RuntimeError(f"line search failed at start {start}")
    raise RuntimeError("unreachable")


def _role(rows):
    data = _read(rows)
    ok = data["valid"]
    host = np.asarray(rows["host"])
    _check(host.shape == ok.shape and host.dtype.kind in "iu", "integer host IDs required")
    _check(ok.any(), "no eligible observations")
    ids = np.unique(host).astype("<i8")
    return ({k: v[ok] for k, v in data.items()}, ids,
            dict(targets=len(ok), eligible=int(ok.sum()), hosts=len(ids),
                 host_digest=hashlib.sha256(ids.tobytes()).hexdigest()))


def train(fit_rows, cal_rows):
    """Fit on one host block and choose shrinkage on another. Return JSON-safe data."""
    f, f_ids, fit_info = _role(fit_rows)
    c, c_ids, cal_info = _role(cal_rows)
    _check(np.intersect1d(f_ids, c_ids).size == 0, "fit and calibration hosts overlap")
    raw = _raw(f)
    stats = dict(mean=raw.mean(axis=0).tolist(), scale=raw.std(axis=0).clip(min=1e-6).tolist())
    x, xc = _design(f, stats), _design(c, stats)
    heads = {}
    for arm in FITTED:
        lines = _log_lines(f, arm)
        starts = [_solve(x, lines, start) for start in STARTS]
        best = min(run["objective"] for run in starts)
        index = next(i for i, run in enumerate(starts) if run["objective"] <= best + 1e-13)
        beta = starts[index]["beta"]
        delta = xc @ beta
        offset, lo, hi = _log_lines(c, arm)
        change = np.clip(delta, -CAP, CAP)
        risks = [_risk(offset + a * change, lo, hi) for a in GRID]
        _check(np.isfinite(risks).all(), "nonfinite calibration risk")
        heads[arm] = dict(beta=beta, strength=GRID[int(np.argmin(risks))],
                          dimensions=len(beta), calibration_risks=risks, starts=starts,
                          chosen_start_index=index, cal_clipped=int((abs(delta) > CAP).sum()),
                          fit_would_clip=int((abs(x @ beta) > CAP).sum()))
    return dict(version=VERSION, stats=stats, heads=heads, features=list(FEATURES),
                knots=list(KNOTS), grid=list(GRID), ridge=RIDGE, clip=CAP,
                fit_eligible=len(x), cal_eligible=len(xc), fit=fit_info, calibrate=cal_info)


def _observation(r, x, arm, head):
    beta = np.asarray(head["beta"], dtype=float)
    _check(beta.shape == (14,) and np.isfinite(beta).all() and head["strength"] in GRID,
           "invalid frozen coefficients")
    delta = head["strength"] * np.clip(x @ beta, -CAP, CAP)
    ok = r["valid"]
    # Avoid infinite offsets on invalid rows. Their predictions are replaced below.
    offset = r["z"] if arm == "free" else logit(np.where(ok, r["a0"], .5))
    t = offset + delta
    g, gc = expit(t), expit(-t)
    b = r["b"]
    mass = g if arm == "free" else b + (1-b) * g
    if arm in ("free", "lower"):
        complement = gc if arm == "free" else gc * expit(-r["x"][:, 0])
        target = mass * r["h"] + complement * r["k"]
        fallback = r["h"] + r["k"]
    else:
        target = gc * r["p"] + g * (r["h"] if arm == "convex" else r["copy"])
        fallback = r["stock"]
    return dict(mass=np.where(ok, mass, r["s"]), prob=np.where(ok, target, fallback))


def predict(rows, params):
    """Return each arm's prefix mass and observed-token probability without refitting."""
    _check(params["version"] == VERSION and tuple(params["features"]) == FEATURES
           and tuple(params["knots"]) == KNOTS and params["clip"] == CAP
           and tuple(params["grid"]) == GRID, "incompatible frozen model")
    r = _read(rows)
    x = _design(r, params["stats"])
    combined = np.where(r["valid"], r["s"] * r["h"] + expit(-r["z"]) * r["k"],
                        r["h"] + r["k"])
    out = dict(native=dict(mass=r["b"], prob=r["p"]),
               stock=dict(mass=r["s"], prob=r["stock"]),
               combined=dict(mass=r["s"], prob=combined))
    for arm in FITTED:
        out[arm] = _observation(r, x, arm, params["heads"][arm])
    for name, result in out.items():
        p, m = result["prob"], result["mass"]
        _check(((p > 0) & (p <= 1 + 1e-12) & (m >= 0) & (m <= 1 + 1e-12)).all(),
               "invalid prediction " + name)
    return out

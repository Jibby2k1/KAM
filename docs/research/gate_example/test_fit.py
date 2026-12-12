"""CPU-only generated tape checks. Run with python -B test_fit.py."""
import copy
import json

import numpy as np
from scipy.special import expit, logit
import matched_gate as fit
import paired_scores
import cross


def make(n, offset):
    rng = np.random.default_rng(812 + offset)
    b = expit(rng.normal(.85, 1.9, n))
    a = .2 * rng.beta(2., 3., n)
    s = b + a * (1 - b)
    f, g = rng.normal(size=(2, n))
    # Four words with S = {0,1}. Generate all normalized laws before drawing a label.
    native = expit(2 * f)
    learned = expit(2 * f + 2 * g)
    edited = expit(2 * g)
    outside = expit(rng.normal(size=n))
    pair = lambda t: np.column_stack((t, 1-t))
    cat = lambda t, u: np.column_stack((pair(t), pair(u)))
    p = cat(native, outside) * np.repeat(pair(b), 2, axis=1)
    h = np.column_stack((pair(learned), np.zeros((n, 2))))
    k = np.column_stack((np.zeros((n, 2)), pair(outside)))
    raw = np.column_stack((pair(edited), np.zeros((n, 2))))
    prob = expit(logit(s) - .45 + .35 * g)
    hit = rng.random(n) < prob
    yi = np.where(hit, rng.random(n) > learned, (rng.random(n) > outside).astype(int) + 2)
    assert np.array_equal(hit, yi < 2)
    target = lambda q: q[np.arange(n), yi]
    x = np.column_stack((logit(b), f, g, f - g, abs(native-learned), outside))
    return dict(s=s, a0=a, b=b, z=logit(s), x=x, host=np.arange(n) % 32 + offset,
                hit=hit, h=target(h), k=target(k), copy=target(raw), p=target(p),
                stock=target((1-a[:, None])*p + a[:, None]*raw), valid=np.ones(n, bool))


def gradients(tape):
    r = fit._read(tape)
    raw = fit._raw(r)
    x = fit._design(r, dict(mean=raw.mean(0), scale=raw.std(0).clip(min=1e-6)))
    beta = np.linspace(-.15, .15, 14)
    v = np.linspace(.6, -.2, 14)
    for arm in fit.FITTED:
        offset, lo, hi = fit._log_lines(r, arm)
        def evaluate(b):
            t = offset + x @ b
            loss = fit._risk(t, lo, hi) + fit.RIDGE / 2 * (b @ b)
            g, h = fit._derivatives(x, t, lo, hi, b)
            return loss, g, h
        step = 1e-5
        _, grad, hess = evaluate(beta)
        a, da, _ = evaluate(beta + step*v)
        b, db, _ = evaluate(beta - step*v)
        np.testing.assert_allclose((a-b)/(2*step), grad @ v, atol=2e-9)
        np.testing.assert_allclose((da-db)/(2*step), hess @ v, atol=2e-9)
        np.testing.assert_allclose(fit._risk(offset, lo, hi),
                                   -np.log(np.exp(lo)*expit(-offset)+np.exp(hi)*expit(offset)).mean(),
                                   atol=2e-14)


def paired(t, m, score):
    """Independently recover each grouped log loss and all calibration counts."""
    use = np.arange(len(t["z"])) % 3 != 1
    report = paired_scores.score(t, m, mask=use)
    crossed = cross.grouped(t, *cross.evaluate(t, m), use)
    assert report["hosts"] == crossed["hosts"]
    assert report["counts"] == crossed["counts"]
    assert sum(report["counts"]["all"]) == use.sum()
    for arm, outputs in score.items():
        sums = report["losses"][arm]
        truth = [-np.log(outputs["prob"][use & (t["host"] == i)]).sum()
                 for i in report["hosts"]]
        np.testing.assert_allclose(sums["token"], truth, atol=1e-11, rtol=0)
        bins = np.asarray(report["calibration"][arm])
        np.testing.assert_allclose(bins.sum(0),
                                   [use.sum(), outputs["mass"][use].sum(), t["hit"][use].sum()])
    for arm, key in (("raw", "Bc"), ("convex", "Ah"), ("stock", "Oc")):
        for field in ("token", "conditional", "event", "hit", "miss"):
            np.testing.assert_allclose(report["losses"][arm][field], crossed["losses"][key][field],
                                       atol=1e-10, rtol=0)


def check():
    f, c, t = make(3600, 0), make(1800, 50), make(1800, 100)
    gradients(f)
    try:
        fit.train(f, f)
        raise AssertionError("accepted overlapping hosts")
    except ValueError as exc:
        assert "overlap" in str(exc)
    m = json.loads(json.dumps(fit.train(f, c), allow_nan=False))
    score = fit.predict(t, m)
    assert tuple(score) == fit.ARMS
    paired(t, m, score)
    # Changing the calibration sample can affect shrinkage, never the fitted weights.
    alternate = fit.train(f, make(1800, 90))
    assert alternate["stats"] == m["stats"]
    for arm, head in m["heads"].items():
        np.testing.assert_allclose(head["beta"], alternate["heads"][arm]["beta"], rtol=0, atol=1e-12)
        assert head["strength"] == fit.GRID[int(np.argmin(head["calibration_risks"]))]
        for run in head["starts"]:
            assert run["gradient_inf"] <= fit.GRAD_TOL and run["min_eigenvalue"] >= -fit.EIG_TOL
        check_risk = -np.log(fit.predict(c, m)[arm]["prob"]).mean()
        np.testing.assert_allclose(check_risk, min(head["calibration_risks"]), atol=1e-14)
        if arm != "free":
            assert np.all(score[arm]["mass"] >= t["b"])
    zero = copy.deepcopy(m)
    for head in zero["heads"].values():
        head["strength"] = 0.
    base = fit.predict(t, zero)
    for arm in fit.FITTED:
        np.testing.assert_allclose(base[arm]["mass"], t["s"], atol=1e-14)
    for arm in ("free", "lower"):
        np.testing.assert_allclose(base[arm]["prob"], base["combined"]["prob"], atol=1e-14)
    np.testing.assert_allclose(base["raw"]["prob"], t["stock"], atol=1e-14)
    convex = (1-t["a0"])*t["p"] + t["a0"]*t["h"]
    np.testing.assert_allclose(base["convex"]["prob"], convex, atol=1e-14)
    # Swap observed labels and all target-dependent inputs, keeping prefix forecasts fixed.
    other = {k: v.copy() for k, v in t.items()}
    other["hit"] = ~t["hit"]
    other["h"] = other["hit"] * .5
    other["k"] = t["hit"] * .5
    other["copy"] = other["hit"] * .5
    other["p"] = (other["hit"] * t["b"] + t["hit"] * (1-t["b"])) * .5
    other["stock"] = (1-t["a0"])*other["p"] + t["a0"]*other["copy"]
    for arm, val in fit.predict(other, m).items():
        np.testing.assert_array_equal(score[arm]["mass"], val["mass"])
    # Empty and universal support must leave the deterministic event alone.
    for universal in (0, 1):
        edge = dict(t, b=np.full_like(t["b"], universal), s=np.full_like(t["s"], universal),
                    valid=np.zeros_like(t["valid"]), hit=np.full_like(t["hit"], universal),
                    z=np.zeros_like(t["z"]), a0=np.zeros_like(t["a0"]), h=universal*t["p"],
                    k=(1-universal)*t["p"])
        out = fit.predict(edge, m)
        for arm in fit.FITTED:
            np.testing.assert_array_equal(out[arm]["mass"], edge["s"])
            ref = "combined" if arm in ("free", "lower") else "stock"
            np.testing.assert_array_equal(out[arm]["prob"], out[ref]["prob"])
    print("ok", {k: max(s["gradient_inf"] for s in v["starts"]) for k, v in m["heads"].items()})


if __name__ == "__main__":
    check()

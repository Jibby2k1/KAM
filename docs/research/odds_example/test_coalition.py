"""CPU checks for all feature subsets on generated data. Run with python test_coalition.py."""
from itertools import permutations
import json

import numpy as np

from coalition import ARMS, SETS, cols, features, fit_sets, logits
from membership import FEATURES, train
from solver import RIDGE, STRENGTHS


def tape(rng, n, groups, first_host):
    z = rng.normal(size=n)
    x = rng.normal(size=(n, 6))
    score = z + 0.8 * x[:, 0] + 0.65 * (x[:, 2] - x[:, 3])
    y = rng.random(n) < 1 / (1 + np.exp(-score))
    return z, x, y, first_host + np.arange(n) % groups


def design(rows, training):
    """Construct each test matrix from raw inputs and fit-only statistics."""
    def raw(data):
        z, x = data[:2]
        hinges = [np.maximum(z - k, 0) for k in (-3, -1.5, -0.5, 0.5, 1.5, 3)]
        return np.column_stack([z, *hinges, x, x[:, 2] - x[:, 3]])

    fit = raw(training)
    normalized = (raw(rows) - fit.mean(0)) / np.maximum(fit.std(0), 1e-6)
    return np.column_stack([np.ones(len(normalized)), normalized])


def marginal_gains(losses):
    """Average the change in loss over every insertion order."""
    gain = np.zeros((6, *losses.shape[1:]))
    for order in permutations(range(6)):
        mask = 0
        for j in order:
            nxt = mask | (1 << j)
            gain[j] += losses[mask] - losses[nxt]
            mask = nxt
    return gain / 720


def run():
    rng = np.random.default_rng(481)
    fit = tape(rng, 2048, 128, 0)
    cal = tape(rng, 512, 64, 128)
    test = tape(rng, 384, 32, 192)
    # Extreme held features exercise clipping without changing the fit.
    test[1][:2, 2] = [1e3, -1e3]
    params = fit_sets(fit, cal, train(fit, cal))
    assert FEATURES == ("native_odds", "log_width", "native_entropy", "learned_entropy",
                        "conditional_tv", "outside_entropy")
    assert SETS == tuple(f"mask{i:02d}" for i in range(64))
    assert set(params["fits"]) == {*SETS, "gap"}
    assert cols("mask19") == [*range(8), 8, 9, 12]
    assert STRENGTHS == (0, 0.25, 0.5, 0.75, 1)
    z, x, y, _ = test
    pred = logits(z, x, params)
    assert len(pred) == len(ARMS) == 77 and set(pred) == set(ARMS)
    assert np.isfinite(np.stack(list(pred.values()))).all()
    matrices = [design(rows, fit) for rows in (fit, cal, test)]
    for rows, reference in zip((fit, cal, test), matrices):
        np.testing.assert_allclose(features(*rows[:2], params), reference, atol=1e-11, rtol=1e-12)

    max_grad = 0.0
    clipped = 0
    for k, rec in params["fits"].items():
        extra = [14] if k == "gap" else [8+j for j in range(6) if int(k[4:]) & (1 << j)]
        columns = [*range(8), *extra]
        assert cols(k) == columns
        a, b, c = [mat[:, columns] for mat in matrices]
        beta = np.array(rec["beta"])
        assert beta.shape == (len(columns),)
        probabilities = 1 / (1 + np.exp(-(fit[0] + a @ beta)))
        grad = a.T @ (probabilities - fit[2]) / len(a) + RIDGE * beta
        max_grad = max(max_grad, float(abs(grad).max()))
        val = cal[0] + np.outer(STRENGTHS, np.clip(b @ beta, -8, 8))
        risks = (np.logaddexp(0, val) - cal[2] * val).mean(axis=1)
        np.testing.assert_allclose(rec["risks"], risks, rtol=0, atol=1e-12)
        assert rec["strength"] == STRENGTHS[np.argmin(risks)]
        change = c @ beta
        clipped += int(np.count_nonzero(abs(change) > 8))
        expected = z + rec["strength"] * np.clip(change, -8, 8)
        np.testing.assert_allclose(pred[k], expected, rtol=0, atol=1e-11)
    assert max_grad <= 1.01e-10 and clipped > 0
    for mask, name in [(0, "spline8"), (1, "odds_only"), (62, "without_odds"), (63, "geometry")]:
        np.testing.assert_allclose(pred[SETS[mask]], pred[name], rtol=0, atol=1e-8)
    # Scoring a subset in reverse order must give the same per-row forecasts.
    take = np.arange(len(z)-1, -1, -7)
    smaller = logits(z[take], x[take], params)
    for k in ARMS:
        np.testing.assert_allclose(smaller[k], pred[k][take], rtol=0, atol=1e-11)

    loss = np.stack([np.logaddexp(0, np.where(y, -pred[k], pred[k])) for k in SETS])
    residual = np.max(abs(marginal_gains(loss).sum(0) - (loss[0] - loss[63])))
    assert residual < 1e-11
    interaction = np.array([float(not (m & 2 and m & 8)) for m in range(64)])
    np.testing.assert_allclose(marginal_gains(interaction), [0, .5, 0, .5, 0, 0])
    return dict(forecasts=len(pred), fitted_subsets=len(SETS), test_prefixes=len(y),
                insertion_orders=720, clipped_residuals=clipped, max_gradient=max_grad,
                max_shapley_error=float(residual))


def test_coalition():
    run()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))

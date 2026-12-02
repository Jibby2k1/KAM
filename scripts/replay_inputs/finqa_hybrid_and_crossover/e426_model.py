"""Deterministic FP64 score fusion and nonnegative convex fit on full query lists."""

from itertools import product
from math import fsum

import numpy as np

from e424_io import need


LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1)
TOLERANCE = 1e-8
MAX_STEPS = 100
ARMIJO = 1e-4
CENTER = np.array([1., 0., 0.], np.float64)
METRICS = {"complete_at_3", "recall_at_3", "positive_nll"}


def stable_ranking(scores, offsets):
    ranks = np.empty(scores.shape, dtype=np.int32)
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        ranks[..., lo:hi] = np.argsort(-scores[..., lo:hi], axis=-1, kind="stable")
    return ranks


def cosine_logits(panel, factors=None, chunk=1024):
    queries = panel.query_vectors.astype(np.float64)
    keys = panel.key_vectors.astype(np.float64)
    emit = np.empty(len(panel.kref), dtype=np.float64)
    occurrence_query = np.repeat(panel.qref, panel.sizes)
    if factors is not None:
        u, v = (factors[name].astype(np.float64) for name in ("u", "v"))
        query_projection = np.einsum("ij,jk->ik", queries, u, optimize=False)
        key_projection = np.einsum("ij,jk->ik", keys, v, optimize=False)
    for lo in range(0, len(emit), chunk):
        hi = min(lo + chunk, len(emit))
        qref, kref = occurrence_query[lo:hi], panel.kref[lo:hi]
        dot = np.einsum("ij,ij->i", queries[qref], keys[kref], optimize=False)
        if factors is not None:
            dot += np.einsum("ij,ij->i", query_projection[qref], key_projection[kref], optimize=False)
        emit[lo:hi] = 20. * dot
    need(np.isfinite(emit).all(), "e426-nonfinite-frozen-logit")
    return emit


def design(panel, raw_lexical):
    lexical = raw_lexical.copy()
    for lo, hi in zip(panel.offsets[:-1], panel.offsets[1:], strict=True):
        values = lexical[lo:hi]
        low, high = values.min(), values.max()
        values[:] = (values - low) / (high - low) if high > low else 0.
    result = np.column_stack((cosine_logits(panel), lexical, panel.kinds))
    need(result.dtype == np.float64 and np.isfinite(result).all(), "e426-design-variables")
    return result


def linear_score(x, weights):
    return np.einsum("ij,j->i", x, weights, optimize=False)


def metrics(offsets, supports, logits):
    ranks = stable_ranking(logits, offsets)
    complete, recall, losses = [], [], []
    for lo, hi, gold in zip(offsets[:-1], offsets[1:], supports, strict=True):
        best = ranks[lo:min(hi, lo + 3)]
        hits = len(set(best).intersection(gold))
        scores = logits[lo:hi]
        maximum = float(scores.max())
        complete.append(hits == len(gold))
        recall.append(hits / len(gold))
        losses.append(maximum + np.log(np.exp(scores - maximum).sum()) - scores[list(gold)].mean())
    size = len(supports)
    return {"complete_at_3": sum(complete) / size, "recall_at_3": fsum(recall) / size,
            "positive_nll": fsum(losses) / size}


class Objective:
    def __init__(self, x, offsets, supports, l2):
        self.x = x
        self.left = offsets[:-1]
        self.by_occurrence = np.repeat(np.arange(len(self.left)), np.diff(offsets))
        self.n = len(supports)
        means = [x[lo + np.asarray(gold)].mean(axis=0)
                 for lo, gold in zip(self.left, supports, strict=True)]
        self.target = np.asarray(means).mean(axis=0)
        self.xx = np.einsum("ij,ik->ijk", x, x, optimize=False)
        self.l2 = l2

    def evaluate(self, weights, derivatives):
        logits = linear_score(self.x, weights)
        peaks = np.maximum.reduceat(logits, self.left)
        softmax_terms = np.exp(logits - peaks[self.by_occurrence])
        row_sums = np.add.reduceat(softmax_terms, self.left)
        shift = weights - CENTER
        value = float((np.log(row_sums) + peaks).mean() - self.target @ weights + self.l2 * (shift @ shift))
        if not derivatives:
            return value
        probabilities = softmax_terms / row_sums[self.by_occurrence]
        means = np.add.reduceat(self.x * probabilities[:, None], self.left, axis=0)
        gradient = means.mean(axis=0) - self.target + 2. * self.l2 * shift
        second = np.einsum("i,ijk->jk", probabilities, self.xx, optimize=False) / self.n
        centered = np.einsum("ij,ik->jk", means, means, optimize=False) / self.n
        hessian = second - centered + 2. * self.l2 * np.eye(3)
        return value, gradient, hessian


def newton_face(objective, active):
    free = np.array([i for i in range(3) if i not in active])
    weights = CENTER.copy()
    weights[list(active)] = 0.
    for step in range(MAX_STEPS + 1):
        value, grad, hessian = objective.evaluate(weights, derivatives=True)
        constrained_grad = grad[free]
        if np.max(abs(constrained_grad)) <= TOLERANCE:
            return weights, value, grad, step
        direction = np.linalg.solve(hessian[np.ix_(free, free)], -constrained_grad)
        slope = float(constrained_grad @ direction)
        need(np.isfinite(direction).all() and slope < 0, "e426-newton-descent")
        trial = weights.copy()
        for power in range(32):
            scale = 0.5**power
            trial[free] = weights[free] + scale * direction
            candidate = objective.evaluate(trial, derivatives=False)
            if np.isfinite(candidate) and candidate <= value + ARMIJO * scale * slope + 2e-14 * max(1., abs(value)):
                weights = trial.copy()
                break
        else:
            need(False, "e426-newton-line-search")
    need(False, "e426-newton-step-cap")


def constrained_optimum(x, offsets, supports, penalty):
    objective = Objective(x, offsets, supports, penalty)
    feasible = []
    for flags in product((False, True), repeat=2):
        active = tuple(i for i, status in enumerate(flags) if status)
        weights, _, _, steps = newton_face(objective, active)
        if (weights[:2] < -TOLERANCE).any():
            continue
        weights[:2] = np.maximum(0., weights[:2])
        value, grad, _ = objective.evaluate(weights, derivatives=True)
        projected = weights - (weights - grad)
        projected[:2] = weights[:2] - np.maximum(0., weights[:2] - grad[:2])
        error = float(np.max(abs(projected)))
        if error <= 2 * TOLERANCE:
            feasible.append((float(value), list(map(float, weights)), steps, error))
    need(bool(feasible), "e426-optimality-certificate")
    value, weights, steps, error = min(feasible)
    return np.asarray(weights, dtype=np.float64), {"penalized_fit_loss": value,
                                                  "selected_face_steps": steps,
                                                  "projected_gradient_inf": error}


def order_choice(row):
    return (-row["complete_at_3"], -row["recall_at_3"], row["positive_nll"], -row["lambda"])


def fit(fit_panel, fit_lex, tune_panel, tune_lex):
    need(set(fit_panel.groups).isdisjoint(tune_panel.groups), "e426-train-component-intersection")
    x_fit = design(fit_panel, fit_lex)
    x_tune = design(tune_panel, tune_lex)
    grid = []
    for penalty in LAMBDAS:
        weights, fit_metrics = constrained_optimum(x_fit, fit_panel.offsets, fit_panel.supports, penalty)
        tuning_metrics = metrics(tune_panel.offsets, tune_panel.supports, linear_score(x_tune, weights))
        grid.append({"lambda": penalty, "coefficients": weights.tolist(), **fit_metrics, **tuning_metrics})
    return grid, dict(min(grid, key=order_choice))

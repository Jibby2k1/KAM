"""Matrix-free proposal and outward/exact squared-norm dual witnesses."""

from fractions import Fraction
from math import isfinite, isqrt
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, minimize


FLOORS = (Fraction(0), Fraction(1, 100), Fraction(1, 40), Fraction(1, 20), Fraction(1, 10))
DECIMAL_SCALE = 10**12
CALLS = 96
SEARCH_SECONDS = 150
ENCLOSURE_SECONDS = 150


def need(valid, why):
    if not valid:
        raise ValueError("e604-" + why)


class Objective:
    def __init__(self, study, demand):
        self.study = study
        self.demand = demand

    def matrix(self, lam):
        study = self.study
        signed = (np.bincount(study.pos, weights=lam, minlength=len(study.keys)) -
                  np.bincount(study.neg, weights=lam, minlength=len(study.keys)))
        rows = np.empty_like(study.q)
        for row, lo, hi in zip(rows, study.starts[:-1], study.starts[1:], strict=True):
            row[:] = signed[lo:hi] @ study.keys[lo:hi]
        return study.q.T @ rows

    def adjoint(self, matrix):
        study = self.study
        values = study.scores(study.q @ matrix)
        return values[study.pos] - values[study.neg]

    def value_grad(self, lam):
        c = self.matrix(lam)
        return .5 * float(np.sum(c*c)) - float(lam @ self.demand), self.adjoint(c) - self.demand


def fit_trial(study, demand, start, ancestor, stop):
    calls, best, optimum = 0, None, float("inf")
    obj = Objective(study, demand)

    def evaluate(values):
        nonlocal calls, best, optimum
        ancestor.live(stop)
        if calls >= CALLS:
            raise ancestor.Budget()
        calls += 1
        value, grad = obj.value_grad(values)
        if isfinite(value) and np.isfinite(grad).all() and np.isfinite(values).all() and np.min(values) >= 0.:
            if value < optimum:
                best, optimum = values.copy(), value
        return value, grad

    started = perf_counter()
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            solver = minimize(evaluate, start, method="L-BFGS-B", jac=True, bounds=Bounds(0., np.inf),
                              options={"maxfun": CALLS, "maxiter": CALLS, "maxcor": 10,
                                       "ftol": 2.**-35, "gtol": 2.**-20, "maxls": 16})
        status = int(solver.status)
    except ancestor.Budget:
        status = "call_or_clock_stop"
    return best, {"calls": calls, "numerical_status": status, "wall_seconds": perf_counter() - started}


def witness(deficit_lower, energy_upper):
    need(isfinite(energy_upper) and energy_upper >= 0., "finite_frobenius_energy_enclosure")
    if deficit_lower <= 0 or energy_upper == 0.:
        return Fraction(0), Fraction(0)
    u = Fraction(energy_upper)
    scale = deficit_lower / u
    result = 2 * scale * deficit_lower - scale**2 * u
    need(result == deficit_lower**2 / u and result > 0, "exact_dual_ray_scale_and_value")
    return result, scale


def format_ticks(ticks):
    return f"{ticks // DECIMAL_SCALE}.{ticks % DECIMAL_SCALE:012d}"


def exact_ticks(square, strict_lower):
    need(square >= 0, "nonnegative_exact_squared_bound")
    if square == 0:
        return 0
    whole = square.numerator * DECIMAL_SCALE**2
    if strict_lower:
        ticks = isqrt((whole - 1) // square.denominator)
        need(Fraction(ticks, DECIMAL_SCALE)**2 < square <= Fraction(ticks + 1, DECIMAL_SCALE)**2,
             "strict_lower_rounding")
    else:
        ticks = isqrt(whole // square.denominator)
        if Fraction(ticks, DECIMAL_SCALE)**2 < square:
            ticks += 1
        need(Fraction(ticks - 1, DECIMAL_SCALE)**2 < square <= Fraction(ticks, DECIMAL_SCALE)**2,
             "upward_upper_rounding")
    return ticks


def analyze(panel, ancestor):
    started = perf_counter()
    study = ancestor.Study(panel)
    trials = {"uniform": np.ones(study.m, dtype=np.int64)}
    proposal_log = {}
    warm = np.zeros(study.m, dtype=np.float64)
    stop = started + SEARCH_SECONDS
    try:
        for floor in FLOORS:
            ancestor.live(stop)
            deficit = float(floor) - study.backbone
            a = ancestor.quantized(np.maximum(0., deficit))
            if a is not None:
                trials[f"deficit:{floor}"] = a
            proposed, note = fit_trial(study, deficit, warm, ancestor, stop)
            proposal_log[str(floor)] = note
            a = ancestor.quantized(proposed)
            if a is not None:
                trials[f"dual:{floor}"] = a
                warm = proposed
    except ancestor.Budget:
        proposal_log["bounded_clock_stop"] = True
    stop = perf_counter() + ENCLOSURE_SECONDS
    best = {str(f): (Fraction(0), Fraction(0), None) for f in FLOORS}
    rows = {}
    for name, a in trials.items():
        try:
            ancestor.live(stop)
            C = study.exact_c(a, stop)
            backing = float(ancestor.o.sum_out(np.diag(C[1]), 0, True))
            upper = ancestor.norm_square_upper(C)
            ancestor.live(stop)
        except ancestor.Budget:
            break
        need(isfinite(backing), "finite_baseline_trace_enclosure")
        rows[name] = {"normalized_backbone_upper_binary64_hex": backing.hex(),
                      "frobenius_energy_upper_binary64_hex": upper.hex()}
        for floor in FLOORS:
            value, scale = witness(floor - Fraction(backing), upper)
            if value > best[str(floor)][0]:
                best[str(floor)] = (value, scale, name)
    profile = {}
    for floor, (value, scale, name) in best.items():
        profile[floor] = {
            "squared_norm_lower_exact": str(value), "ray_scale_exact": str(scale), "winning_fixed_trial": name,
            "strict_norm_lower": format_ticks(exact_ticks(value, True)) if value > 0 else None,
        }
    return {"floors": profile, "witness_enclosures": rows, "numerical_proposal_diagnostics": proposal_log,
            "comparison_occurrences": study.m, "endpoints": study.ends, "width": study.d,
            "enclosure_clock_stopped": len(rows) < len(trials), "all_elapsed_seconds": perf_counter() - started}

"""Prospectively fixed buffered full-roster proposals and independent dyadic brackets."""

from fractions import Fraction
from math import isfinite
import resource
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, minimize


FLOORS = (Fraction(0), Fraction(1, 10))
BUFFERS = (Fraction(1, 16), Fraction(1, 32), Fraction(1, 128), Fraction(1, 1024))
CORRECTION_BUFFER = Fraction(1, 128)
CORRECTION_TRIGGER = Fraction(1, 2**18)
RESCALE_STEP = 1 << 20
RESCALE_MAX = 32
CALLS = 384
SEARCH_SECONDS = 180
CORRECTION_SECONDS = 60
PRIMAL_SECONDS = 180
DUAL_SECONDS = 80
NEAR_RATIO = Fraction(21, 20)
RSS_BYTES = 4*1024**3


class Budget(Exception):
    pass


def need(ok, why):
    if not ok:
        raise ValueError("e612-" + why)


def peak_rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value*(1 if sys.platform=="darwin" else 1024)


def check_rss():
    need(peak_rss() <= RSS_BYTES, "peak_rss_guard")


def live(end):
    check_rss()
    if perf_counter() >= end:
        raise Budget()


class FullOperator:
    def __init__(self, legacy):
        self.legacy = legacy
        self.study = legacy.s
        ix = np.arange(self.study.m, dtype=np.int64)
        norm = legacy.active_scale(ix)
        need(np.isfinite(norm).all() and np.min(norm) >= 0., "finite_original_atom_norms")
        self.ix = ix[norm > 0.]
        self.norm = norm[self.ix]
        self.zero = len(ix) - len(self.ix)

    def dual_to_raw(self, x):
        return x/self.norm

    def matrix(self, x):
        return self.legacy.unnormalized_matrix(self.ix, self.dual_to_raw(x))

    def grad(self, w):
        return self.legacy.score_change(w, self.ix)/self.norm

    def direction(self, x):
        out = np.zeros(self.study.m, np.float64)
        out[self.ix] = self.dual_to_raw(x)
        return out

    def minimum(self, x):
        margins = self.study.backbone + self.legacy.score_change(x)
        need(np.isfinite(margins).all(), "finite_nominal_every_comparison")
        return float(margins.min())


def solve(op, original_deficit, warm, deadline):
    if not len(op.ix):
        return None, {"calls": 0, "status": "no_nonzero_atoms"}
    wanted = original_deficit[op.ix]/op.norm
    calls = 0
    best = None
    objective_min = float("inf")

    def evaluate(coeff):
        nonlocal calls, best, objective_min
        live(deadline)
        if calls >= CALLS:
            raise Budget
        calls += 1
        matrix = op.matrix(coeff)
        value = .5*float(np.sum(matrix*matrix)) - float(coeff@wanted)
        gradient = op.grad(matrix)-wanted
        if (isfinite(value) and np.isfinite(gradient).all() and np.isfinite(coeff).all()
                and (coeff >= 0.).all() and value < objective_min):
            best, objective_min = coeff.copy(), value
        return value, gradient

    try:
        with np.errstate(over="ignore", invalid="ignore"):
            out = minimize(evaluate, warm, method="L-BFGS-B", jac=True, bounds=Bounds(0., np.inf),
                           options={"maxfun": CALLS, "maxiter": CALLS, "maxcor": 16, "maxls": 24,
                                    "ftol": 2.**-40, "gtol": 2.**-25})
        log = {"calls": calls, "status": int(out.status)}
    except Budget:
        log = {"calls": calls, "status": "bounded_call_or_clock_stop"}
    return best, log


def proposal_row(op, matrix, name, direction, rows):
    need(np.isfinite(matrix).all(), "finite_proposal_matrix")
    norm_sq = float(np.sum(matrix*matrix))
    need(isfinite(norm_sq), "finite_nominal_proposal_norm")
    current = {"name": name, "matrix": matrix, "direction": direction,
               "nominal_minimum_actual_margin": op.minimum(matrix), "nominal_squared_norm": norm_sq}
    rows.append(current)


def propose(op, floor):
    warm = np.zeros(len(op.ix), np.float64)
    zero = np.zeros((op.study.d, op.study.d), np.float64)
    rows, phases = [], []
    proposal_row(op, zero, "zero", None, rows)
    stop = perf_counter()+SEARCH_SECONDS
    for buffer in BUFFERS:
        name = "buffer:" + str(buffer)
        coeff, log = solve(op, float(floor+buffer)-op.study.backbone, warm, stop)
        phases.append({"name": name, **log})
        if coeff is not None:
            warm = coeff
            proposal_row(op, op.matrix(coeff), name, op.direction(coeff), rows)
        if perf_counter() >= stop:
            break
    largest = min(rows, key=lambda r: (-r["nominal_minimum_actual_margin"], r["nominal_squared_norm"]))
    correction = "not_needed_nominal_buffer_pass"
    if largest["nominal_minimum_actual_margin"] <= float(floor+CORRECTION_TRIGGER):
        parent = largest["matrix"]
        demand = float(floor+CORRECTION_BUFFER) - (op.study.backbone + op.legacy.score_change(parent))
        coeff, log = solve(op, demand, np.zeros_like(warm), perf_counter()+CORRECTION_SECONDS)
        correction = largest["name"]
        phases.append({"name": "full_minimum_displacement", "starting_proposal": correction, **log})
        if coeff is not None:
            proposal_row(op, parent + op.matrix(coeff), "full_minimum_displacement",
                         op.direction(coeff), rows)
    return rows, {"phases": phases, "nominal_correction_started_from": correction}


class ExactMargins:
    """Store exact source integers once, then independently certify full original endpoint extrema."""

    def __init__(self, panel, exact, raw, deadline):
        self.q, self.qden = exact.exact_rows(panel.source_queries)
        self.keys, self.signs = [], []
        self.exact, self.raw = exact, raw
        for lo, hi in zip(panel.starts[:-1], panel.starts[1:], strict=True):
            exact.live(deadline)
            check_rss()
            self.keys.append(exact.exact_rows(panel.source_keys[lo:hi]))
            flags = panel.signs[lo:hi]
            pos, neg = np.flatnonzero(flags == 1), np.flatnonzero(flags == -1)
            need(len(pos) and len(neg) and len(pos)+len(neg) == hi-lo, "exact_original_signed_endpoint_shape")
            self.signs.append((tuple(pos), tuple(neg)))
        need(len(self.keys)==len(self.q), "independent_original_endpoints")

    def margins(self, wire, deadline):
        matrix, denominator, _ = wire
        total = matrix.copy()
        for i in range(total.shape[0]):
            total[i,i] += denominator
        applied = self.exact.exact_matmul(self.q, total, deadline)
        out = []
        for row, (key, kd), (positives, negatives) in zip(applied, self.keys, self.signs, strict=True):
            self.exact.live(deadline)
            check_rss()
            scores = self.raw.score_bank(row, key)
            g = min(scores[i] for i in positives) - max(scores[j] for j in negatives)
            out.append(Fraction(g, denominator*self.qden*kd))
        return tuple(out)


def dyadic_rescale(wire, margins, floor):
    minimum = min(margins)
    if not 0 < minimum <= floor:
        return None
    wanted = (floor+CORRECTION_TRIGGER)/minimum
    ticks = -(-(wanted.numerator*RESCALE_STEP)//wanted.denominator)
    factor = Fraction(ticks, RESCALE_STEP)
    if factor > RESCALE_MAX:
        return None
    need(factor >= wanted and factor-Fraction(1, RESCALE_STEP) < wanted and factor > 1,
         "conservative_smallest_dyadic_effective_scale")
    scaled = tuple(x*factor for x in margins)
    need(all(x > floor for x in scaled) and min(scaled)==factor*minimum, "all_rescaled_gaps_exact")
    w, den, _ = wire
    d = w.shape[0]
    norm = Fraction(sum(int(x)**2 for x in w.flat), den**2)
    trace = Fraction(sum(int(w[i,i]) for i in range(d)), den)
    a,b = factor.numerator, factor.denominator
    energy = Fraction(sum((a*int(w[i,j])+((a-b)*den if i==j else 0))**2
                          for i in range(d) for j in range(d)), (b*den)**2)
    need(energy == factor**2*norm+2*factor*(factor-1)*trace+(factor-1)**2*d,
         "independent_exact_rescaled_norm")
    return {"method": "exact_dyadic_effective_scale", "scale_exact": str(factor),
            "minimum_raw_margin_exact": str(min(scaled)), "original_endpoints_verified": len(scaled),
            "squared_norm_upper_exact": str(energy)}


def primal_check(wire, margins, floor, energy):
    minimum = min(margins)
    row = {"exact_unscaled_minimum_raw_margin": str(minimum),
           "exact_unscaled_squared_norm": str(energy(wire)),
           "exact_endpoints_at_or_below_floor": sum(x <= floor for x in margins),
           "every_original_endpoint_verified": len(margins)}
    if minimum > floor:
        upper = {"method": "direct_dyadic_verified", "minimum_raw_margin_exact": str(minimum),
                 "original_endpoints_verified": len(margins), "squared_norm_upper_exact": row["exact_unscaled_squared_norm"]}
    else:
        upper = dyadic_rescale(wire, margins, floor)
    return row, upper


def certify(panel, modules, ancestor, legacy, old_floors, dual):
    begin = perf_counter()
    exact, raw, _ = modules
    op = FullOperator(legacy.SignedOperator(ancestor.Study(panel)))
    searches, candidates = {}, {}
    for floor in FLOORS:
        candidates[floor], searches[str(floor)] = propose(op, floor)
    search_seconds = perf_counter()-begin

    primal_start = perf_counter()
    stop = primal_start+PRIMAL_SECONDS
    verifier, checked, primal_entries = None, {}, {}
    feasible = {f: [] for f in FLOORS}
    for source, rows in candidates.items():
        for trial in rows:
            identifier = str(source)+"/"+trial["name"]
            metadata = {k:v for k,v in trial.items() if k not in {"matrix","direction"}}
            primal_entries[identifier] = metadata
            try:
                exact.live(stop)
                check_rss()
                wire = exact.residual_wire(trial["matrix"])
                if wire[2] not in checked:
                    if verifier is None:
                        verifier = ExactMargins(panel,exact,raw,stop)
                    margins = verifier.margins(wire,stop)
                    need(len(margins)==len(panel.source_queries), "all_exact_primal_endpoints")
                    checked[wire[2]] = margins
                margins = checked[wire[2]]
                metadata["status"] = "all_endpoint_extrema_exact"
                metadata["floors"] = per_floor = {}
                for floor in FLOORS:
                    row, upper = primal_check(wire,margins,floor,legacy.squared_energy)
                    per_floor[str(floor)] = {"rounded": row, "verified_upper": upper}
                    if upper is not None:
                        feasible[floor].append({"proposal":identifier,**upper})
            except exact.Budget:
                metadata["status"] = "bounded_primal_exact_clock"
            except ValueError as error:
                if str(error)!="e501-bounded-fp64-to-exact-int64-quantization":
                    raise
                metadata["status"] = "proposal_outside_dyadic_quantization_range"
    primal_seconds = perf_counter()-primal_start

    dual_start = perf_counter()
    stop = dual_start+DUAL_SECONDS
    lower = dict.fromkeys(FLOORS,Fraction(0))
    dual_entries = {}
    for source, rows in candidates.items():
        for trial in rows:
            if trial["direction"] is None:
                continue
            identifier = str(source)+"/"+trial["name"]
            if perf_counter() >= stop:
                dual_entries[identifier] = {"status":"bounded_dual_exact_clock"}
                continue
            coeff = ancestor.quantized(trial["direction"])
            if coeff is None:
                dual_entries[identifier] = {"status":"no_positive_multiplier_mass"}
                continue
            try:
                enclosed = op.study.exact_c(coeff,stop)
                trace = float(ancestor.o.sum_out(np.diag(enclosed[1]),0,True))
                energy = ancestor.norm_square_upper(enclosed)
                ancestor.live(stop)
                check_rss()
            except ancestor.Budget:
                dual_entries[identifier] = {"status":"bounded_dual_exact_clock"}
                continue
            need(isfinite(trace) and isfinite(energy), "finite_outward_dual")
            bounds = {f:dual.witness(f-Fraction(trace),energy)[0] for f in FLOORS}
            lower = {f:max(lower[f],bounds[f]) for f in FLOORS}
            dual_entries[identifier] = {"status":"original_outward_integer_direction",
                                        "nonzero_multipliers_after_rounding":int(np.count_nonzero(coeff)),
                                        "base_trace_upper_hex":trace.hex(),"frob_energy_upper_hex":energy.hex(),
                                        "squared_norm_lower_exact":{str(f):str(b) for f,b in bounds.items()}}
    dual_seconds = perf_counter()-dual_start

    def square(upper):
        return Fraction(upper["squared_norm_upper_exact"])

    floors = {}
    for floor in FLOORS:
        old = old_floors[str(floor)]
        lo = Fraction(old["best_squared_norm_lower_exact"])
        hi = Fraction(old["best_squared_norm_upper_exact"])
        choices = feasible[floor]
        direct, scaled = (min((x for x in choices if x["method"]==method),key=square,default=None)
                          for method in ("direct_dyadic_verified","exact_dyadic_effective_scale"))
        upper = min(choices,key=square,default=None)
        bracket = legacy.report_bracket(lower[floor],upper,lo,hi,dual)
        bracket.update({"best_new_direct_upper":direct,"best_new_scaled_upper":scaled,
                        "direct_upper_improves_e608":direct is not None and square(direct)<hi,
                        "within_five_percent_exact_threshold":str(NEAR_RATIO)})
        floors[str(floor)] = bracket
    return {"comparison_occurrences":op.study.m,"zero_atoms_retained_for_verification":op.zero,
            "search":searches,"rounded_primal_dispositions":primal_entries,"new_dual_witnesses":dual_entries,
            "distinct_dyadic_proposals_scored":len(checked),"floors":floors,
            "phase_wall_seconds":{"search":search_seconds,"exact_primal":primal_seconds,"outward_dual":dual_seconds}}

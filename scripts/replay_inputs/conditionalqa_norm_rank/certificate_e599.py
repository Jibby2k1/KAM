"""Exact-input outward Gram certificates over fixed retrieval comparisons."""

from fractions import Fraction
from math import isqrt
from time import perf_counter

import numpy as np

import outward as o


FLOORS = (Fraction(0), Fraction(1, 10), Fraction(1, 4))
RANKS = (1, 2, 4, 8, 16, 32, 64, "full")
MAX_COMPARISONS = 605_000
MAX_WEIGHT = 1 << 20
ITERATIONS = 32
DECIMAL_SCALE = 10 ** 12
PROPOSE_SEC = 90
ENCLOSE_SEC = 300


class Budget(Exception):
    pass


def need(valid, reason):
    if not valid:
        raise ValueError("e599-" + reason)


def live(stop):
    if perf_counter() > stop:
        raise Budget()


class Study:
    def __init__(self, panel):
        self.q = panel.q
        self.keys = panel.source_keys.astype(np.float64)
        self.starts = panel.starts
        self.groups = panel.groups
        self.d = panel.dims
        self.widths = np.diff(self.starts)
        self.ends = len(self.q)
        sizes, lists = [], []
        for lo, hi in zip(self.starts[:-1], self.starts[1:], strict=True):
            p = np.flatnonzero(panel.signs[lo:hi] == 1) + lo
            n = np.flatnonzero(panel.signs[lo:hi] == -1) + lo
            need(len(p) * len(n) > 0 and len(p) + len(n) == hi - lo, "both_exclusive_signs")
            sizes.append(len(p) * len(n))
            lists.append((p, n))
        self.m = sum(sizes)
        need(0 < self.m <= MAX_COMPARISONS, "bounded_full_comparison_count")
        self.pos = np.concatenate([np.repeat(p, len(n)) for p, n in lists])
        self.neg = np.concatenate([np.tile(n, len(p)) for p, n in lists])
        need(self.pos.shape == self.neg.shape == (self.m,), "comparison_multiplicity")
        nom = self.scores(self.q)
        self.backbone = nom[self.pos] - nom[self.neg]

    def scores(self, qmap):
        key_scores = np.empty(len(self.keys), dtype=np.float64)
        for row, lo, hi in zip(qmap, self.starts[:-1], self.starts[1:], strict=True):
            key_scores[lo:hi] = self.keys[lo:hi] @ row
        return key_scores

    def atom(self, index, demand):
        p, n = self.pos[index], self.neg[index]
        return np.outer(self.q[self.groups[p]], self.keys[p] - self.keys[n]) / demand[index]

    def frank_wolfe(self, demand, stop):
        admitted = np.flatnonzero(demand >= 2 ** -10)
        if len(admitted) == 0:
            return None
        first = int(np.argmax(demand))
        c = self.atom(first, demand)
        simplex = np.zeros(self.m, dtype=np.float64)
        simplex[first] = 1.
        for _ in range(ITERATIONS):
            live(stop)
            scores = self.scores(self.q @ c)
            gradient = (scores[self.pos[admitted]] - scores[self.neg[admitted]]) / demand[admitted]
            selected = int(admitted[np.argmin(gradient)])
            direction = self.atom(selected, demand) - c
            den = float(np.sum(direction * direction))
            if den == 0.:
                break
            alpha = float(np.clip(-np.sum(c * direction) / den, 0., 1.))
            if alpha == 0.:
                break
            c += alpha * direction
            simplex *= 1. - alpha
            simplex[selected] += alpha
        return np.divide(simplex, demand, out=np.zeros_like(simplex), where=simplex > 0)

    def exact_c(self, weights, stop):
        need(weights.dtype == np.int64 and weights.shape == (self.m,) and
             np.min(weights) >= 0 and np.max(weights) <= MAX_WEIGHT, "fixed_nonnegative_exact_integers")
        mass = int(weights.sum())
        need(0 < mass < 2 ** 53, "bounded_exact_positive_integer_mass")
        signed = np.zeros(len(self.keys), dtype=np.int64)
        np.add.at(signed, self.pos, weights)
        np.add.at(signed, self.neg, -weights)
        need(np.abs(signed).max() <= mass and int(signed.sum()) == 0, "exact_cancelled_signed_mass")
        q = self.q
        lows = np.zeros_like(q)
        highs = np.zeros_like(q)
        for j in range(int(max(self.widths))):
            if j % 8 == 0:
                live(stop)
            idx = self.starts[:-1] + j
            mask = (self.widths > j)
            active = idx[mask]
            dot = signed[active, None].astype(np.float64) * self.keys[active]
            lows[mask] = o.lower(lows[mask] + o.lower(dot))
            highs[mask] = o.upper(highs[mask] + o.upper(dot))
        key_sums = o.positive_scale((lows, highs), float(mass))
        mid = midpoint(key_sums)
        dif = o.radius_at(key_sums, mid)
        live(stop)
        dot = o.dot_interval(q.T, mid)
        live(stop)
        error = o.dot_interval(np.abs(q).T, dif)[1]
        return o.widen(dot, np.maximum(0., error))


def quantized(values):
    if values is None:
        return None
    need(np.isfinite(values).all() and np.min(values) >= 0., "finite_nonnegative_proposal")
    maximum = float(np.max(values))
    if maximum == 0:
        return None
    return np.rint((values / maximum) * MAX_WEIGHT).astype(np.int64)


def midpoint(bounds):
    return bounds[0] + (bounds[1] - bounds[0]) * .5


def norm_square_upper(bounds):
    return float(o.sum_out(o.sum_out(o.square(bounds)[1], 0, True), 0, True))


def op_upper_symmetric(bounds):
    return float(np.max(o.sum_out(o.abs_upper(bounds), 1, True)))


def up_sqrt(upper):
    need(np.isfinite(upper) and upper >= 0., "finite_nonnegative_energy_upper")
    proposed = float(o.upper(np.sqrt(upper)))
    need(Fraction(proposed) ** 2 >= Fraction(upper), "exact_upper_sqrt_verified")
    return proposed


def proposed_spectrum(bounds, stop):
    d = len(bounds[0])
    center = midpoint(bounds)
    radius = o.radius_at(bounds, center)
    C_error = up_sqrt(norm_square_upper(o.exact(radius)))
    C0_norm = up_sqrt(norm_square_upper(o.exact(center)))
    arg_shift = o.upper(o.upper((2 * C0_norm) * C_error) + o.upper(C_error * C_error))
    live(stop)
    G = o.dot_interval(center.T, center)
    nominal = center.T @ center
    try:
        e, V = np.linalg.eigh(nominal)
    except np.linalg.LinAlgError:
        return None
    e = np.maximum(e[::-1], 0.)
    V = np.ascontiguousarray(V[:, ::-1])
    need(np.isfinite(e).all() and np.isfinite(V).all(), "finite_gram_spectral_proposals")
    live(stop)
    shift_I = o.minus(o.dot_interval(V, V.T), o.exact(np.eye(d)))
    delta = op_upper_symmetric(shift_I)
    V_e_float = V * e
    V_e_error = o.radius_at((o.lower(V_e_float), o.upper(V_e_float)), V_e_float)
    correction = o.upper(np.max(V_e_error, axis=1)[:, None] *
                         o.sum_out(np.abs(V.T), 0, True)[None, :])
    live(stop)
    reconstruction = o.widen(o.dot_interval(V_e_float, V.T), correction)
    epsilon = float(o.upper(op_upper_symmetric(o.minus(G, reconstruction)) + arg_shift))
    col_sq = o.sum_out(o.square(o.exact(V))[1], 0, True)
    need(np.isfinite(delta) and np.isfinite(epsilon) and np.isfinite(col_sq).all(),
         "finite_reconstruction_error_enclosure")
    return e, col_sq, delta, epsilon


def spectral_clipping_upper(spectral, rank):
    e, col_sq, delta, epsilon = spectral
    tau = e[rank - 1]
    main = o.upper(rank * o.upper(epsilon + o.upper(tau * o.upper(1. + delta))))
    positive_tail = np.maximum(0., o.upper(e - tau))
    extra = o.sum_out(o.upper(positive_tail * col_sq), 0, True)
    return float(o.upper(main + extra))


def energy_caps(bounds, stop):
    frob = norm_square_upper(bounds)
    spectral = proposed_spectrum(bounds, stop)
    d = len(bounds[0])
    caps = {}
    for rank in RANKS:
        r = d if rank == "full" else min(rank, d)
        clip = None if spectral is None or r == d else spectral_clipping_upper(spectral, r)
        cap = frob if clip is None else min(frob, clip)
        need(np.isfinite(cap) and cap >= 0., "finite_nonnegative_gram_cap")
        caps[str(rank)] = (cap, "direct-frobenius" if cap == frob else "verified-gram-clipping")
    residue = None if spectral is None else (float(spectral[2]), float(spectral[3]))
    return caps, residue


def strict_ticks(deficit, energy):
    need(np.isfinite(energy) and energy >= 0, "finite_energy_for_exact_ratio")
    if deficit <= 0 or energy == 0.:
        return 0
    squared = deficit**2 / Fraction(energy)
    m = isqrt((squared.numerator * DECIMAL_SCALE**2 - 1) // squared.denominator)
    need(Fraction(m, DECIMAL_SCALE) ** 2 < squared <= Fraction(m + 1, DECIMAL_SCALE) ** 2,
         "strict_downward_decimal_root")
    return m


def format_ticks(n):
    return f"{n // DECIMAL_SCALE}.{n % DECIMAL_SCALE:012d}"


def analyze(panel):
    begin = perf_counter()
    study = Study(panel)
    pool = {"uniform": np.ones(study.m, dtype=np.int64)}
    statuses = {"uniform": "fixed_positive_mass"}
    try:
        for floor in FLOORS:
            live(begin + PROPOSE_SEC)
            demand = float(floor) - study.backbone
            deficit_key = f"deficit:{floor}"
            deficit_trial = quantized(np.maximum(0., demand))
            statuses[deficit_key] = "fixed_quantized_positive_mass" if deficit_trial is not None else "no_positive_trial"
            if deficit_trial is not None:
                pool[deficit_key] = deficit_trial
            fw_key = f"frank_wolfe:{floor}"
            fw_trial = quantized(study.frank_wolfe(demand, begin + PROPOSE_SEC))
            statuses[fw_key] = "fixed_quantized_positive_mass" if fw_trial is not None else "no_positive_trial"
            if fw_trial is not None:
                pool[fw_key] = fw_trial
    except Budget:
        statuses["proposal_clock"] = "bounded_stop"

    trials = {}
    best = {str(floor): {str(rank): None for rank in RANKS} for floor in FLOORS}
    stop = perf_counter() + ENCLOSE_SEC
    for name, weights in pool.items():
        try:
            live(stop)
            bounds = study.exact_c(weights, stop)
            c_trace_upper = float(o.sum_out(np.diag(bounds[1]), 0, True))
            need(np.isfinite(c_trace_upper), "finite_exact_trace_upper")
            caps, residue = energy_caps(bounds, stop)
            live(stop)
        except Budget:
            statuses["certificate_clock"] = "bounded_stop"
            break
        trials[name] = {
            "verified_spectral_reconstruction": residue is not None,
            "orthogonality_operator_error_upper_binary64_hex": None if residue is None else residue[0].hex(),
            "gram_reconstruction_operator_error_upper_binary64_hex": None if residue is None else residue[1].hex(),
            "normalized_backbone_upper_binary64_hex": c_trace_upper.hex(),
            "energy_upper_binary64_hex_by_rank": {rank: v[0].hex() for rank, v in caps.items()},
            "energy_cap_method_by_rank": {rank: v[1] for rank, v in caps.items()},
        }
        for floor in FLOORS:
            deficit = floor - Fraction(c_trace_upper)
            for rank, (energy, mode) in caps.items():
                ticks = strict_ticks(deficit, energy)
                prev = best[str(floor)][rank]
                if ticks and (prev is None or ticks > prev["bound_ticks_1e_12"]):
                    best[str(floor)][rank] = {
                        "bound_ticks_1e_12": ticks, "strict_frobenius_norm_lower": format_ticks(ticks),
                        "witness": name, "energy_upper_binary64_hex": energy.hex(),
                        "weighted_deficit_lower_exact": str(deficit), "method": mode,
                    }
    return {
        "endpoints": study.ends, "matrix_dimensions": study.d, "exclusive_key_occurrences": len(study.keys),
        "registered_signed_comparisons": study.m, "proposal_status": statuses, "verified_witnesses": trials,
        "strict_necessary_frobenius_norm_by_floor_and_rank": best,
        "wall_seconds": perf_counter() - begin,
    }

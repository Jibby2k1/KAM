"""Exact postprojection gauge comparison of a fixed one-query bilinear scorer."""

import numpy as np


ARMS = ("zero", "ordinary", "directional")
ABSTRACT_DIRECTION_NAMES = ("axis0", "axis1", "signed0", "signed1")
DIRECTION_SEED = 603091
POW2 = 12
RADII = (2.0**-6, 2.0**-3)
SECANT_LIMIT = 2.0**-33
NUMERIC_GEOMETRY_LIMIT = 2.0**-40


class GaugeStop(ValueError):
    """A scientific stop whose code has no row or input content."""


def check(condition, code):
    if not condition:
        raise GaugeStop(code)


def same_bits(a, b):
    return (a.dtype == b.dtype == np.float64 and a.shape == b.shape
            and np.array_equal(a.view(np.uint64), b.view(np.uint64)))


def scale_axis(value, power):
    out = value.copy(order="C")
    out[..., 0] = np.ldexp(out[..., 0], power)
    check(np.isfinite(out).all()
          and same_bits(np.ldexp(out[..., 0], -power), value[..., 0]),
          "gauge-operand-rescale-not-exactly-reversible")
    return out


def fixed_directions(dimension):
    rng = np.random.Generator(np.random.PCG64(DIRECTION_SEED))
    unit = np.zeros((2, dimension), np.float64)
    unit[0, 0] = unit[1, 1] = 1.
    signs = (2*rng.integers(0, 2, size=(2, dimension), dtype=np.int64) - 1)*2.0**-5
    return np.vstack((unit, signs))


def project(query, residual):
    return query + query @ residual


def score(projected, keys, ptr):
    """Same shape, BLAS operation and multiplication order as E492."""
    output = np.empty(len(keys), dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        output[lo:hi] = 20.*(keys[lo:hi] @ projected[i])
    check(np.isfinite(output).all(), "nonfinite-score-field")
    return output


def stable_order(values, ptr):
    return np.concatenate([np.argsort(-values[lo:hi], kind="stable").astype(np.int32)
                           for lo, hi in zip(ptr[:-1], ptr[1:], strict=True)])


def probabilities(field, ptr):
    output = np.empty_like(field)
    for lo, hi in zip(ptr[:-1], ptr[1:], strict=True):
        logits = field[lo:hi]
        steps = np.exp(logits - logits.max())
        output[lo:hi] = steps / steps.sum()
    check(np.isfinite(output).all(), "nonfinite-softmax")
    return output


def fisher(prob, direction_logits, ptr):
    out = np.empty(len(ptr)-1, dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        p = prob[lo:hi]
        score_slope = direction_logits[lo:hi]
        mean = np.sum(p*score_slope)
        out[i] = np.sum(p*np.square(score_slope-mean))
    check(np.isfinite(out).all() and (out >= 0.).all(), "nonfinite-or-negative-fisher")
    return out


def stats(a):
    return {"min": float(a.min()), "mean": float(a.mean()), "max": float(a.max())}


def covariance_metrics(z):
    center = z - z.mean(axis=0)
    cov = (center.T @ center)/len(z)
    eig = np.linalg.eigvalsh(cov)
    check(np.isfinite(eig).all() and eig[0] >= -NUMERIC_GEOMETRY_LIMIT*max(1., abs(eig[-1])),
          "covariance-psd-arithmetic-check")
    eig = np.maximum(eig, 0.)
    trace = float(np.trace(cov))
    check(trace >= 0. and np.isfinite(trace), "bad-covariance-trace")
    if not np.any(eig):
        return cov, {"trace": trace, "top_eigenvalue_share": None,
                     "participation_ratio": None, "entropy_effective_rank": None}
    mass = eig[eig > 0.] / eig.sum()
    return cov, {"trace": trace, "top_eigenvalue_share": float(mass[-1]),
                 "participation_ratio": float(1./np.sum(np.square(mass))),
                 "entropy_effective_rank": float(np.exp(-np.sum(mass*np.log(mass))))}


def checked_geometry(z, zg):
    cov, original = covariance_metrics(z)
    covg, gauge = covariance_metrics(zg)
    transported = scale_axis(scale_axis(np.ascontiguousarray(cov), POW2).T.copy(), POW2).T
    error = float(np.max(np.abs(covg-transported)))
    check(error <= NUMERIC_GEOMETRY_LIMIT*max(1., float(np.max(np.abs(transported)))),
          "covariance-gauge-congruence-miss")
    return {"original": original, "gauge": gauge, "congruence_max_abs_error": error,
            "congruence_bitwise": same_bits(covg, transported)}


def run_all_arms(query, keys, ptr, matrices, archived, archived_ranks):
    """Admission and pure diagnostic. Input bundle has no labels or pair structure."""
    n, dims = query.shape
    total = len(keys)
    check(query.dtype == keys.dtype == np.float32 and query.ndim == 2
          and keys.shape == (total, dims) and dims >= 2 and n >= 2 and n < 1024 and total < 90000
          and ptr.dtype == np.int64 and ptr.shape == (n+1,) and ptr[0] == 0 and ptr[-1] == total
          and (np.diff(ptr) > 0).all() and (np.diff(ptr) <= 1200).all()
          and np.isfinite(query).all() and np.isfinite(keys).all()
          and tuple(matrices) == tuple(archived) == tuple(archived_ranks) == ARMS,
          "complete-fixed-bare-score-roster")
    check(all(w.dtype == np.float64 and w.shape == (dims, dims) and np.isfinite(w).all()
              for w in matrices.values()) and not matrices["zero"].any(),
          "complete-frozen-three-matrix-roster")
    q = np.ascontiguousarray(query, dtype=np.float64)
    k = np.ascontiguousarray(keys, dtype=np.float64)
    projected = {name: project(q, matrices[name]) for name in ARMS}
    baseline = {name: score(projected[name], k, ptr) for name in ARMS}
    for name in ARMS:
        s0 = baseline[name]
        check(same_bits(s0, archived[name]), "archived-raw-score-bits-miss")
        check(archived_ranks[name].dtype == np.int32
              and np.array_equal(stable_order(s0, ptr), archived_ranks[name]),
              "archived-stable-rank-miss")
    k_gauge = scale_axis(k, -POW2)
    directions = fixed_directions(dims)
    results = {}
    for name in ARMS:
        z, m, s0 = projected[name], matrices[name], baseline[name]
        zg = scale_axis(z, POW2)
        gauge = score(zg, k_gauge, ptr)
        check(same_bits(s0, gauge), "base-gauge-score-bits-miss")
        p, pg = probabilities(s0, ptr), probabilities(gauge, ptr)
        check(same_bits(p, pg), "base-gauge-probability-bits-miss")
        arm = {"baseline_full_bank_exact_scores": total, "baseline_full_bank_exact_lists": n,
               "baseline_banks_with_ties": sum(int(np.unique(s0[lo:hi]).size < hi-lo)
                                             for lo, hi in zip(ptr[:-1], ptr[1:], strict=True)),
               "directions": {}}
        projected_directions = project(directions, m)
        for direction_name, u, u_projected in zip(ABSTRACT_DIRECTION_NAMES, directions,
                                                   projected_directions, strict=True):
            direct_z = np.broadcast_to(u_projected, z.shape)
            direct = score(direct_z, k, ptr)
            direct_gauge = score(scale_axis(direct_z, POW2), k_gauge, ptr)
            check(same_bits(direct, direct_gauge), "analytic-jvp-gauge-score-bits-miss")
            jvp_fisher = fisher(p, direct, ptr)
            check(same_bits(jvp_fisher, fisher(pg, direct_gauge, ptr)), "analytic-gauge-fisher-bits-miss")
            row = {"analytic_jvp_exact_scores": total, "analytic_fisher_exact_requests": n,
                   "analytic_fisher": stats(jvp_fisher), "radii": []}
            for r in RADII:
                plus, minus = project(q+r*u, m), project(q-r*u, m)
                sp, sm = score(plus, k, ptr), score(minus, k, ptr)
                gp = score(scale_axis(plus, POW2), k_gauge, ptr)
                gm = score(scale_axis(minus, POW2), k_gauge, ptr)
                check(same_bits(sp, gp) and same_bits(sm, gm), "endpoint-gauge-score-bits-miss")
                delta, delta_g = (sp-sm)/(2*r), (gp-gm)/(2*r)
                check(same_bits(delta, delta_g), "secant-gauge-score-bits-miss")
                secant_fisher = fisher(p, delta, ptr)
                check(same_bits(secant_fisher, fisher(pg, delta_g, ptr)), "secant-gauge-fisher-bits-miss")
                maximum = max(1., float(np.max(np.abs(direct))), float(np.max(np.abs(sp))),
                              float(np.max(np.abs(sm))))
                linear_error = float(np.max(np.abs(delta-direct)))
                check(linear_error <= SECANT_LIMIT*maximum, "finite-secant-linear-approximation-miss")
                row["radii"].append({"dyadic_radius": r, "both_endpoint_exact_scores": 2*total,
                                     "secant_exact_scores": total, "secant_fisher_exact_requests": n,
                                     "secant_fisher": stats(secant_fisher),
                                     "secant_jvp_max_abs_score_error": linear_error,
                                     "secant_jvp_max_relative_to_scale": linear_error/maximum,
                                     "secant_analytic_max_abs_fisher_difference":
                                         float(np.max(np.abs(secant_fisher-jvp_fisher)))})
            arm["directions"][direction_name] = row
        arm["query_covariance"] = checked_geometry(z, zg)
        results[name] = arm
    return {"passed": True, "requests": n, "candidate_occurrences": total, "dimension": dims,
            "score_scale": 20, "gauge_coordinate": 0, "gauge_power_of_two": POW2, "direction_seed": DIRECTION_SEED,
            "arm_order": list(ARMS), "arms": results,
            "rank_and_tie_parity_implied_by_exact_score_bits": True}

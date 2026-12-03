"""Independent outward E661 product-unit resolution certificate on the frozen E651 chart."""

from fractions import Fraction
from math import isfinite

import numpy as np
from scipy import linalg

import construct_e640 as e640
import interval_e620 as iv
import observe_e651 as e651
import outward as out


STUDY = "kam-e661-product-chart-resolution-v1"
PROTOCOL_SHA256 = "531e67162e2334f103ebec3370918f8433924ad19ddc84fb952641061377c519"
RHO = float.fromhex("0x1.0e05fc00e1274p-6")
SCALE_SLACK = 1.0 - 2.0**-19
GRID_BITS = (12, 16, 20, 24, 28, 32, 36)


class Stop(ValueError):
    """A bounded source or arithmetic check stopped this certificate."""


def need(condition, reason):
    if not condition:
        raise Stop("e661-" + reason)


def endpoints(interval):
    return {"lower": float(interval[0]), "upper": float(interval[1])}


def inverse_product(nominal, exact, *, proposal=None):
    """Return the stored B and an exact-real enclosure of T B."""
    n = len(nominal)
    need(n > 0 and nominal.shape == exact[0].shape == exact[1].shape == (n, n)
         and np.isfinite(nominal).all(), "square-finite-selected-operator")
    iv.finite(exact)
    try:
        inverse = np.linalg.solve(nominal, np.eye(n, dtype="<f8")) if proposal is None else proposal
    except np.linalg.LinAlgError:
        raise Stop("e661-singular-nominal-selected-operator") from None
    need(type(inverse) is np.ndarray and inverse.dtype.str == "<f8" and inverse.shape == (n, n)
         and np.isfinite(inverse).all() and np.max(np.abs(inverse)) <= 2.**60,
         "finite-stored-inverse-proposal")
    transformed = iv.matmul(exact, iv.point(inverse), tight=True)
    identity = iv.point(np.eye(n, dtype="<f8"))
    residual = out.minus(identity, transformed)
    e = e651.frobenius_upper(residual)
    need(isfinite(e) and 0 <= e < 1, "right-inverse-residual-not-below-one")
    return inverse, transformed, e


def product_column_energies(projected, offsets, inverse, deadline):
    """Per-column squared RMS under independent uniform query, bank and ordered pair."""
    rank, width = projected.rank, projected.width
    need(inverse.shape == (width, width) and offsets.ndim == 1 and len(offsets) > 1
         and offsets[0] == 0 and offsets[-1] == len(projected.key[0])
         and np.all(np.diff(offsets) >= 2), "complete-chart-and-product-bank-shapes")
    n_banks = len(offsets) - 1
    n_q = len(projected.query[0])
    need(n_q == 2 * n_banks and rank > 0, "two-query-occurrences-per-product-bank")
    q_second_moment = out.positive_scale(
        iv.matmul(iv.transpose(projected.query), projected.query, tight=True), n_q
    )
    covariance = iv.expand(q_second_moment, 2)
    totals = iv.point(np.zeros(width, dtype="<f8"))
    inverse_exact = iv.point(inverse)
    for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
        e640.guard(deadline)
        n = int(hi - lo)
        block = tuple(a[lo:hi].reshape(n * rank, width) for a in projected.key)
        transformed = iv.matmul(block, inverse_exact, tight=True)
        centered = iv.centered(tuple(a.reshape(n, rank, width) for a in transformed), 0)
        products = out.multiply(iv.expand(centered, 2), iv.expand(centered, 1))
        key_second_moments = out.add_all(products, 0)
        energy_by_coordinate = out.multiply(covariance, key_second_moments)
        columns = tuple(a.reshape(rank * rank, width) for a in energy_by_coordinate)
        # The mean ordered-distinct squared difference equals 2/(n-1)
        # times the centered sum of pointwise squares for this bank.
        bank_energy = out.positive_scale(iv.scale(out.add_all(columns, 0), 2.0), n - 1)
        totals = out.plus(totals, bank_energy)
    energies = iv.finite(out.positive_scale(totals, n_banks))
    need(np.all(energies[1] >= 0), "nonnegative-product-column-energy")
    return np.maximum(0.0, energies[0]), energies[1]


def quantization_grid(amplification_upper, witness_score_max, width, rho):
    """Test fixed raw-contrast grid steps with strict midpoint inequalities."""
    root_width = iv.sqrt_limit(float(width), True)
    rows = {}
    for bits in GRID_BITS:
        half_step = 2.0**(-bits - 1)
        input_error = float(out.upper(root_width * half_step))
        product_error = float(out.upper(amplification_upper * input_error))
        need(isfinite(product_error), "finite-grid-reconstruction-error-upper")
        ambiguity = witness_score_max < half_step
        recovery = Fraction(product_error) <= Fraction(rho) / 20
        need(not (ambiguity and recovery), "consistent-grid-decisions")
        if ambiguity:
            decision = "ambiguity-certified"
        elif recovery:
            decision = "recovery-certified"
        else:
            decision = "unresolved"
        rows[str(bits)] = {
            "raw_half_step": half_step,
            "witness_maps_both_worlds_to_zero_certified": ambiguity,
            "worst_case_product_error_upper": product_error,
            "recovery_within_five_percent_of_dose_certified": recovery,
            "resolution_decision": decision,
        }
    return rows


def certify_resolution(transformed, inverse_residual_upper, energies, *, rho=RHO):
    """Compare directed amplification bounds and qualify the one locked witness."""
    width = len(energies[0])
    need(width > 0 and energies[0].shape == energies[1].shape == (width,)
         and transformed[0].shape == transformed[1].shape == (width, width)
         and 0 <= inverse_residual_upper < 1 and type(rho) is float and isfinite(rho) and rho > 0,
         "finite-complete-resolution-inputs")
    iv.finite(transformed)
    iv.finite(energies)
    need(np.all(energies[0] >= 0) and np.any(energies[1] > 0), "valid-product-energy-intervals")
    total_upper = float(iv.reduce_all(energies)[1])
    product_frobenius_upper = iv.sqrt_limit(total_upper, True)
    denominator_lower = float(out.lower(1.0 - inverse_residual_upper))
    need(denominator_lower > 0, "positive-right-inverse-gap")
    amplification_upper = float(out.upper(product_frobenius_upper / denominator_lower))
    need(isfinite(amplification_upper) and amplification_upper > 0, "finite-product-amplification-upper")

    margins_square = out.add_all(out.square(transformed), 0)
    product_norms = tuple(iv.sqrt_interval((float(lo), float(hi)))
                          for lo, hi in zip(*energies, strict=True))
    margin_uppers = tuple(iv.sqrt_limit(float(hi), True) for hi in margins_square[1])
    need(all(isfinite(x) and x > 0 for x in margin_uppers), "positive-selected-column-norm-uppers")
    amplifications = tuple(max(0.0, float(out.lower(low / upper)))
                           for (low, _), upper in zip(product_norms, margin_uppers, strict=True))
    winner = max(range(width), key=amplifications.__getitem__)
    amplification_lower = amplifications[winner]
    need(0 < amplification_lower <= amplification_upper, "positive-compatible-amplification-bracket")

    norm = product_norms[winner]
    alpha_bound = (Fraction(rho) / Fraction(norm[1])) * Fraction(SCALE_SLACK)
    alpha = float(alpha_bound)
    if Fraction(alpha) > alpha_bound:
        alpha = float(out.lower(alpha))
    need(isfinite(alpha) and alpha > 0 and Fraction(alpha) <= alpha_bound
         < Fraction(float(out.upper(alpha))), "positive-largest-downward-safe-witness-scaling")
    witness_norm = iv.finite(iv.scale(norm, alpha))
    need(Fraction(rho) * Fraction(999, 1000) <= Fraction(float(witness_norm[0]))
         <= Fraction(float(witness_norm[1])) <= Fraction(rho), "witness-outside-registered-product-dose")

    selected_vector = iv.finite(iv.scale(iv.index(transformed, (slice(None), winner)), alpha))
    max_abs = float(np.max(out.abs_upper(selected_vector)))
    need(isfinite(max_abs), "finite-complete-scaled-witness-score-upper")
    return {
        "rank_chart_dimension": width,
        "target_product_dose": rho,
        "target_product_dose_hex": rho.hex(),
        "inverse_residual_frobenius_upper": inverse_residual_upper,
        "product_column_energy_sum_upper": total_upper,
        "product_amplification": endpoints((amplification_lower, amplification_upper)),
        "positive_amplification_lower_bound_columns": sum(a > 0 for a in amplifications),
        "witness_product_norm": endpoints(witness_norm),
        "witness_selected_max_absolute_upper": max_abs,
        "grid": quantization_grid(amplification_upper, max_abs, width, rho),
        "quantization_scope": "raw_residual_score_contrasts_only",
        "model_or_sign_fit_used": False,
        "chart_entries_witness_or_observation_ordinals_emitted": False,
    }


def _investigate(query, banks, deadline, *, rank, width, native, expected_e651=None):
    e640.verify_geometry(query, banks)
    e640.guard(deadline)
    if native:
        need(query.shape == (470, 384) and len(banks) == 235 and sum(map(len, banks)) == 11794,
             "exact-e651-original-fit-shape")
    chart = e651.proposal_chart(query, banks, rank, width, deadline)
    if native:
        need(chart.dimensions == {
            "rank_upper": 6, "chart_columns": 60, "annihilator_endpoints": 378,
            "retained_endpoints": 92, "retained_scalar_rows": 2244,
            "full_fixed_left_coefficients": 2304, "ideal_null_dimension_lower": 60,
        }, "exact-e651-original-fit-constraint-census")
    offsets = np.concatenate(([0], np.cumsum([len(b) for b in banks], dtype=np.int64)))
    keys = np.ascontiguousarray(np.concatenate(banks, axis=0), dtype="<f8")
    cross = e651.complete_rows(offsets, e651.whole_bank_cycle(len(banks)))
    if native:
        need(len(cross) == 23118, "exact-e651-complete-cross-roster")
    need(len(cross) >= width, "complete-cross-roster-sufficient-for-width")

    nominal = e651.nominal_rows(query, keys, chart, cross, deadline)
    _, _, pivots = linalg.qr(nominal.T, mode="economic", pivoting=True, check_finite=False)
    e640.guard(deadline)
    chosen = np.asarray(pivots[:width], dtype=np.int64)
    need(chosen.shape == (width,) and np.unique(chosen).size == width,
         "fixed-first-pivots-distinct")
    rows = cross.select(chosen)
    point = nominal[chosen]
    if expected_e651 is not None:
        selection = expected_e651["fixed_same_size_observation_subsets"]["pivoted_qr"]
        frame = expected_e651["complete_cross_census"]
        cutoff = float(frame["absolute_nominal_rank_cutoff"])
        census = e651.subset_census(point, rows, cutoff)
        need(expected_e651["dimension_certificate"] == chart.dimensions
             and frame["cross_j_minus_zero_rows"] == len(cross)
             and frame["cross_response_columns"] == width
             and all(selection[key] == value for key, value in census.items())
             and selection["certificate_pass"] is True
             and expected_e651["selected_cross_chart_injective"] is True,
             "exact-e651-prior-safe-selection-census")

    projected = e651.ExactChart(query, keys, chart, deadline)
    inverse, transformed, residual = inverse_product(point, projected.bounds(rows))
    energies = product_column_energies(projected, offsets, inverse, deadline)
    report = certify_resolution(transformed, residual, energies)
    e640.guard(deadline)
    return report | {
        "dimensions": chart.dimensions,
        "source_banks": len(banks),
        "source_query_occurrences": len(query),
        "source_candidate_occurrences": int(offsets[-1]),
        "complete_cross_observations": len(cross),
        "fixed_e651_pivot_observations": width,
        "e651_safe_selection_census_exact": expected_e651 is not None,
    }


def investigate(query, banks, deadline, *, expected_e651):
    """Consume only provenanced E651 old-fit arrays and the authenticated summary result."""
    need(isinstance(expected_e651, dict), "authenticated-e651-aggregate-result-required")
    return _investigate(
        query, banks, deadline, rank=e651.RANK, width=e651.WIDTH, native=True,
        expected_e651=expected_e651,
    )

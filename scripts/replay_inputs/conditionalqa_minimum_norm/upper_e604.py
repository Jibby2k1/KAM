"""Optional exact scaled full-width upper witness from the E583 raw incumbent."""

from fractions import Fraction
from time import perf_counter

import dual_e604 as method


def raw_margins(panel, wire, exact, stop):
    matrix, denominator, _ = wire
    q, qden = exact.exact_rows(panel.source_queries)
    effective = matrix.copy()
    for i in range(panel.dims):
        effective[i, i] += denominator
    product = exact.exact_matmul(q, effective, stop)
    margins = []
    for i, (lo, hi) in enumerate(zip(panel.starts[:-1], panel.starts[1:], strict=True)):
        exact.live(stop)
        k, kden = exact.exact_rows(panel.source_keys[lo:hi])
        scores = [sum(int(a)*int(b) for a, b in zip(product[i], key, strict=True)) for key in k]
        positive = [j for j, sign in enumerate(panel.signs[lo:hi]) if sign == 1]
        negative = [j for j, sign in enumerate(panel.signs[lo:hi]) if sign == -1]
        method.need(bool(positive) and bool(negative), "both_original_exclusive_sets_present")
        gap = min(scores[j] for j in positive) - max(scores[j] for j in negative)
        margins.append(Fraction(gap, denominator * qden * kden))
    method.need(len(margins) == len(panel.source_queries), "all_original_raw_endpoints_scored")
    return tuple(margins)


def norm_bounds(wire, margins):
    matrix, denominator, _ = wire
    d = len(matrix)
    minimum = min(margins)
    method.need(minimum > 0, "exact_positive_raw_incumbent")
    magnitude = Fraction(sum(int(x)**2 for x in matrix.ravel()), denominator**2)
    trace = Fraction(sum(int(matrix[i, i]) for i in range(d)), denominator)
    table = {}
    for floor in method.FLOORS:
        t = max(Fraction(1), floor / minimum)
        exact_scaled_gaps = tuple(t * m for m in margins)
        method.need(min(exact_scaled_gaps) == t * minimum and all(gap >= floor for gap in exact_scaled_gaps),
                    "every_original_endpoint_verified_after_positive_scale")
        a, b = t.numerator, t.denominator
        squared = Fraction(sum((a * int(matrix[i, j]) + ((a-b)*denominator if i == j else 0))**2
                               for i in range(d) for j in range(d)), (b*denominator)**2)
        method.need(squared == t**2 * magnitude + 2*t*(t-1)*trace + (t-1)**2*d,
                    "independent_exact_scaled_norm_identity")
        table[str(floor)] = {
            "scale_exact": str(t), "minimum_scaled_raw_margin_exact": str(min(exact_scaled_gaps)),
            "squared_norm_upper_exact": str(squared),
            "norm_upper_upward_decimal": method.format_ticks(method.exact_ticks(squared, False)),
        }
    return table


def replay(panel, owner, modules, historical):
    exact, raw, dense = modules
    solve_stop = perf_counter() + owner.work.SOLVE_SEC
    try:
        candidate, search = owner.work.proposal(panel, dense, exact, solve_stop)
        if candidate is None:
            return {"status": "unresolved_no_e583_proposal"}
        wire = exact.residual_wire(candidate)
        stop = perf_counter() + owner.work.EXACT_SEC
        parent_result = owner.work.exact_candidate(panel, wire, exact, raw, stop)
        if historical != {"status": "exact_full_roster_certificate", **parent_result}:
            return {"status": "unresolved_historical_e583_certificate_not_replayed"}
        margins = raw_margins(panel, wire, exact, stop)
        method.need(min(margins) == Fraction(parent_result["exact_raw_minimum_gap"]) and
                    all(x > 0 for x in margins), "independent_e583_exact_margin_parity")
        floors = norm_bounds(wire, margins)
        exact.live(stop)
    except exact.Budget:
        return {"status": "unresolved_e583_replay_clock"}
    except ValueError as error:
        if str(error) in {"e501-bounded-fp64-to-exact-int64-quantization",
                          "e604-independent_e583_exact_margin_parity"}:
            return {"status": "unresolved_fixed_range_or_independent_replay"}
        raise
    return {
        "status": "exact_verified_full_width_scaled_witnesses", "floors": floors,
        "exact_raw_minimum_gap": str(min(margins)), "original_endpoints_verified": len(margins),
        "historical_all_certificate_fields_replayed": True, "new_raw_residual_wire_sha256": wire[2],
        "historical_residual_matrix_commitment_available": False,
        "original_solver_registry": search,
    }

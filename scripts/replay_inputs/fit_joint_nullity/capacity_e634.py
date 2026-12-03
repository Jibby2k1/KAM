"""Count guaranteed rank-restricted kernel dimensions using only fit bank sizes."""
from itertools import accumulate


def certificate(sizes, query_dimension, key_dimension):
    if (not sizes or min(sizes) < 2 or query_dimension < 1 or key_dimension < 1):
        raise ValueError("e634-inadmissible-dimensions")
    costs = sorted((min(n - 1, key_dimension) for n in sizes for _ in range(2)), reverse=True)
    removed = tuple(accumulate(costs, initial=0))
    remaining = [removed[-1] - removed[min(len(costs), query_dimension - r)]
                 for r in range(query_dimension + 1)]
    dimensions = [max(0, r * key_dimension - remaining[r]) for r in range(query_dimension + 1)]
    best = next((r for r in range(1, query_dimension + 1) if dimensions[r]), None)
    selected = {r for r in (1, 2, 4, 8, 16, 32, 61, query_dimension) if r <= query_dimension}
    if best is not None:
        selected.update(r for r in (best - 1, best, best + 1) if 0 < r <= query_dimension)
    return {
        "complete_bank_rows": sum(sizes),
        "fit_components": len(sizes),
        "endpoint_occurrences": len(costs),
        "independent_product_reference_dimensions": query_dimension * key_dimension,
        "within_bank_observation_dimension_upper": removed[-1],
        "unrestricted_joint_nullity_lower": dimensions[query_dimension],
        "first_constructively_certified_rank_upper": best,
        "width_certificates": [
            {"rank_at_most": r, "fixed_coefficient_space_dimension": r * key_dimension,
             "endpoints_annihilated_by_left_subspace": min(len(costs), query_dimension - r),
             "remaining_joint_equations_upper": remaining[r], "kernel_dimension_lower": dimensions[r]}
            for r in sorted(selected)
        ],
    }

#!/usr/bin/env python3
"""Cross-check exact capacities with a directly formulated binary integer program."""
import hashlib
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_array

import verify
from capacity import compare


def solve(rows, cutoffs, knowledge):
    n = len(rows)
    linear_rows = []
    lower_bounds = []
    for cutoff in cutoffs:
        for known_at in knowledge:
            eligible = [i for i in range(cutoff + 1) if rows[i][1] <= known_at]
            if not eligible:
                continue
            wanted = rows[eligible[-1]][2]
            correct = [i for i in eligible if rows[i][2] == wanted]
            row = np.zeros(n)
            row[correct] = 1
            linear_rows.append(row)
            lower_bounds.append(1)
            for index in eligible:
                if index in correct:
                    continue
                # A wrong retained row cannot win if a higher correct row also survives.
                row = np.zeros(n)
                row[index] = -1
                row[[i for i in correct if i > index]] = 1
                linear_rows.append(row)
                lower_bounds.append(0)
    base = np.stack(linear_rows)
    lower = np.asarray(lower_bounds)

    def run(a, min_values):
        return milp(
            c=np.ones(n),
            integrality=np.ones(n),
            bounds=Bounds(np.zeros(n), np.ones(n)),
            constraints=LinearConstraint(csc_array(a), lb=min_values, ub=np.full(len(min_values), np.inf)),
            options={"mip_rel_gap": 0.0},
        )

    result = run(base, lower)
    if result.status != 0 or result.mip_gap != 0:
        raise ValueError("solver did not certify zero-gap optimum")
    binary = np.rint(result.x).astype(int)
    if not np.allclose(binary, result.x, atol=1e-9) or not np.all(base @ binary >= lower):
        raise ValueError("solver returned an invalid binary certificate")
    choice = set(np.flatnonzero(binary))
    exclude = np.zeros(n)
    exclude[list(choice)] = -1
    alternative = run(np.vstack([base, exclude]), np.append(lower, 1 - len(choice)))
    alternate_same_cost = alternative.status == 0 and round(alternative.fun) == len(choice)
    if alternative.status not in (0, 2) or (alternative.status == 0 and alternative.mip_gap != 0):
        raise ValueError("uncertified tie check")
    return choice, alternate_same_cost


def checked_compare(rows, months, knowledge):
    result, every, coarse = compare(rows, months, knowledge)
    cutoffs = tuple(range(-1, len(rows)))
    ends = tuple(max((i for i, row in enumerate(rows) if row[0] <= month), default=-1) for month in months)
    independent_every, alt_every = solve(rows, cutoffs, knowledge)
    independent_coarse, alt_coarse = solve(rows, (-1, *ends), knowledge)
    if independent_every != every or alt_every:
        raise ValueError("binary-program all-prefix result differs")
    if len(independent_coarse) != len(coarse) or (
        result["whole_month_number_of_minimum_subsets"] > 1
    ) != alt_coarse:
        raise ValueError("binary-program whole-month result differs")
    if not alt_coarse and independent_coarse != coarse:
        raise ValueError("unique binary-program whole-month subset differs")
    return result, every, coarse


def main():
    verify.compare = checked_compare
    design, meta, native = (
        verify.read_pin(name) for name in ("design.json", "metadata-receipt.json", "native-receipt.json")
    )
    checked, _ = verify.bitemporal_comparison(design, meta, native)
    original = verify.read_pin("aggregate.json")
    if checked != original["by_block_and_series"]:
        raise ValueError("independent diagnostic changed original receipts")
    summary = {
        "protocol": design["protocol"],
        "method": "binary integer optimization, zero relative objective gap, integral constraint check, unique set exclusion",
        "scipy_version": scipy.__version__,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "aggregate_sha256": verify.digest((verify.ROOT / "aggregate.json").read_bytes()),
        "independent_exact_capacity_checks": 2 * sum(len(v) for v in checked.values()),
        "matched": True,
    }
    verify.write_json(verify.ROOT / "independent-capacity.json", summary)
    print(summary)


if __name__ == "__main__":
    main()

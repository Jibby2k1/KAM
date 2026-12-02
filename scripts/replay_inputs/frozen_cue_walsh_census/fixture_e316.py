"""Generated-only exact rational oracle and provenance canary for E316."""

from fractions import Fraction as F
from itertools import product
import json

from bare_e316 import FLIPS, MASKS, SIGNS, TEACHER, sign_character, wire_census


def coeff(rows):
    return tuple(
        tuple(F(sum(sign_character(bits, m) * u for bits, u in zip(SIGNS, column)), 16)
              for column in zip(*rows))
        for m in MASKS
    )


def energy(row):
    return sum(x * x for x in row)


def check(rows):
    w = coeff(rows)
    reconstructed = tuple(tuple(sum(sign_character(bits, m) * w[m][k] for m in MASKS)
                                 for k in range(len(w[0]))) for bits in SIGNS)
    assert reconstructed == rows
    total = sum(energy(row) for row in rows) / F(16)
    assert total == sum(energy(c) for c in w)
    for i, j in product(range(len(w[0])), repeat=2):
        direct = sum(row[i] * row[j] for row in rows) / F(16)
        assert direct == sum(c[i] * c[j] for c in w)
    for flip in FLIPS:
        other = tuple(tuple(1-v if (1 << j) & flip else v for j, v in enumerate(row)) for row in SIGNS)
        direct = sum(energy(tuple(a-b for a, b in zip(l, rows[SIGNS.index(r)])))
                     for l, r in zip(rows, other)) / F(16)
        via = 4 * sum(energy(w[m]) for m in MASKS if (m & flip).bit_count() % 2)
        assert direct == via
    return w


def main():
    for mask, other in product(MASKS, repeat=2):
        assert sum(sign_character(bits, mask) * sign_character(bits, other) for bits in SIGNS) == (16 if mask == other else 0)
    const = tuple((3, -4) for s in SIGNS)
    terms = tuple(tuple(sign_character(s, m) for m in TEACHER) for s in SIGNS)
    nuisance = tuple((sign_character(s, 5) + sign_character(s, 3), sign_character(s, 15)) for s in SIGNS)
    factor = tuple(tuple(2 * b - 1 for b in bits) for bits in SIGNS)
    wc, wt, wn, wf = [check(rows) for rows in (const, terms, nuisance, factor)]
    assert not any(energy(wc[m]) for m in MASKS if m != 0)
    assert wt[3] == (1, 0) and wt[12] == (0, 1)
    assert wn[5] == wn[3] == (1, 0) and wn[15] == (0, 1)
    assert all(energy(wf[m]) == 0 for m in TEACHER)
    assert tuple((v[0] * v[1], v[2] * v[3]) for v in factor) == terms
    flipped_orientation = tuple((-v[0], v[1]) for v in terms)
    wt_alt = check(flipped_orientation)
    assert energy(wt[3]) + energy(wt_alt[3]) == 2
    assert (wt[3][0] + wt_alt[3][0]) / 2 == 0

    design = wire_census()
    assert design["logical_rows"] == 104976 and design["physical_batches"] == 365
    assert design["physical_pad_rows_excluded"] == 144 and design["physical_rows"] == 105120
    assert design["nonzero_primitive_signed_rays"] == 5856
    assert sum(design["scalar_q_upper_bin_counts"].values()) == 6561
    evidence = {
        "status": "exact-generated-algebra-and-bare-wire-pass",
        "ortho_products_checked": len(MASKS)**2,
        "rational_fixtures": 5,
        "exact_flip_identities_checked": 5 * len(FLIPS),
        "raw_constant_and_teacher_parities": True,
        "nonlinear_factor_only_counterexample": True,
        "coefficient_energy_without_oriented_covariance_counterexample": True,
        "checkpoint_or_response_access": 0,
        "source": design,
    }
    print(json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()

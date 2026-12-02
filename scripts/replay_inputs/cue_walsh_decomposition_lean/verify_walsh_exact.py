"""Check the four-sign transform with independent exact rational enumeration."""

from fractions import Fraction
from itertools import product
import json
import random


SIGNS = tuple(product((-1, 1), repeat=4))
MASKS = tuple(range(16))


def character(mask, signs):
    value = 1
    for i, sign in enumerate(signs):
        if mask & (1 << i):
            value *= sign
    return value


def coefficient(f, mask):
    return sum(f[s] * character(mask, s) for s in SIGNS) / 16


def main():
    rng = random.Random(70172)
    checks = {"basis_pairs": 0, "reconstruction": 0, "inner_products": 0,
              "vector_energy": 0, "nonconstant_energy": 0, "flip_energies": 0,
              "flip_coefficients": 0, "nonlinear_witness_rows": 0,
              "opposite_context_cancellations": 0}
    for left, right in product(MASKS, repeat=2):
        assert sum(character(left, s) * character(right, s) for s in SIGNS) == 16 * (left == right)
        checks["basis_pairs"] += 1
    for _ in range(64):
        funcs = [{s: Fraction(rng.randint(-30, 30), rng.randint(1, 12)) for s in SIGNS} for _ in range(2)]
        for f in funcs:
            spectrum = tuple(coefficient(f, mask) for mask in MASKS)
            for sign in SIGNS:
                assert sum(a * character(j, sign) for j, a in enumerate(spectrum)) == f[sign]
                checks["reconstruction"] += 1
            assert sum(f[s] ** 2 for s in SIGNS) / 16 - spectrum[0] ** 2 == sum(a ** 2 for a in spectrum[1:])
            checks["nonconstant_energy"] += 1
            for turn in SIGNS:
                differences = {s: f[tuple(x * y for x, y in zip(s, turn))] - f[s] for s in SIGNS}
                for mask in MASKS:
                    assert coefficient(differences, mask) == (character(mask, turn) - 1) * spectrum[mask]
                    checks["flip_coefficients"] += 1
                observed = sum(value ** 2 for value in differences.values()) / 16
                predicted = 4 * sum(a ** 2 for i, a in enumerate(spectrum) if character(i, turn) == -1)
                assert observed == predicted
                checks["flip_energies"] += 1
        left, right = funcs
        assert sum(left[s] * right[s] for s in SIGNS) / 16 == sum(
            coefficient(left, m) * coefficient(right, m) for m in MASKS)
        checks["inner_products"] += 1
        assert sum(sum(f[s] ** 2 for f in funcs) for s in SIGNS) / 16 == sum(
            sum(coefficient(f, m) ** 2 for f in funcs) for m in MASKS)
        checks["vector_energy"] += 1

    first = {s: Fraction(character(1, s)) for s in SIGNS}
    second = {s: Fraction(character(2, s)) for s in SIGNS}
    assert coefficient(first, 3) == coefficient(second, 3) == 0
    for row in SIGNS:
        assert first[row] * second[row] == character(3, row)
        checks["nonlinear_witness_rows"] += 1
    for m in MASKS:
        positive = {s: Fraction(character(m, s)) for s in SIGNS}
        negative = {s: -value for s, value in positive.items()}
        a, b = coefficient(positive, m), coefficient(negative, m)
        assert a + b == 0 and a ** 2 + b ** 2 == 2
        checks["opposite_context_cancellations"] += 1
    print(json.dumps({"status": "verified_four_sign_transform", **checks}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

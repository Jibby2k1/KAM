"""Independent rational enumeration of selective-risk and observation-fiber cases."""
from fractions import Fraction as F
from itertools import product
import json
from random import Random


def brute_coverage(mass, purities):
    oracle = {}
    for count in product(*(range(w + 1) for w in mass)):
        success = sum((value * selected for value, selected in zip(purities, count, strict=True)), F())
        covered = sum(count)
        oracle[covered] = max(oracle.get(covered, F(-1)), success)
    return oracle


def threshold_value(mass, purities, c):
    for cut in sorted(set(purities), reverse=True):
        above = sum(w for w, p in zip(mass, purities, strict=True) if p > cut)
        tie = sum(w for w, p in zip(mass, purities, strict=True) if p == cut)
        if above <= c <= above + tie:
            tie_rate = F(c - above, tie) if tie else F()
            acceptance = [F(1) if p > cut else tie_rate if p == cut else F() for p in purities]
            covered = sum(w*a for w, a in zip(mass, acceptance, strict=True))
            success = sum(w*p*a for w, p, a in zip(mass, purities, acceptance, strict=True))
            dual = cut*c + sum(w*max(p-cut, 0) for w, p in zip(mass, purities, strict=True))
            assert covered == c and success == dual and all(0 <= a <= 1 for a in acceptance)
            return success
    raise ValueError("No threshold reaches this coverage")


def main():
    rng = Random(415069)
    coverage_cases = 0
    for _ in range(480):
        masses = [rng.randrange(5) for _ in range(4)]
        purities = [F(rng.randrange(5), 4) for _ in range(4)]
        for c, brute in brute_coverage(masses, purities).items():
            assert threshold_value(masses, purities, c) == brute
            coverage_cases += 1

    coarsening_cases = equality_cases = 0
    for raw in product(range(3), repeat=6):
        rows = tuple((raw[2 * i], raw[2 * i + 1]) for i in range(3))
        fine_success = sum(map(max, rows))
        for coarsen in ((0, 0, 0), (0, 1, 1), (0, 1, 0), (0, 1, 2)):
            width = 1 + max(coarsen)
            for rule in product((0, 1), repeat=width):
                coarse_success = sum(row[rule[coarsen[i]]] for i, row in enumerate(rows))
                agrees = all(row[rule[coarsen[i]]] == max(row) for i, row in enumerate(rows))
                assert fine_success >= coarse_success and (fine_success == coarse_success) == agrees
                coarsening_cases += 1
                equality_cases += agrees

    # A deterministic class-level policy can attain coverage two only by taking class two.
    # Accept two-thirds of class one to attain the same coverage in expectation.
    mass, purity = (3, 2), (F(9, 10), F(4, 5))
    deterministic = max(sum(w*p*a for w, p, a in zip(mass, purity, v, strict=True))
                        for v in product((0, 1), repeat=2)
                        if sum(w*a for w, a in zip(mass, v, strict=True)) == 2)
    selective = threshold_value(mass, purity, 2)
    assert (deterministic, selective) == (F(8, 5), F(9, 5))
    print(json.dumps({"threshold_expected_coverage_replays": coverage_cases,
                      "coarse_decision_replays": coarsening_cases,
                      "coarse_equality_certificates": equality_cases,
                      "strict_randomized_target_witness": {"covered_mass": 2,
                          "deterministic_correct_mass": str(deterministic),
                          "randomized_correct_mass": str(selective)}}, sort_keys=True))


if __name__ == "__main__":
    main()

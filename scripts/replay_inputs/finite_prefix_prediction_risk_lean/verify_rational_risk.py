"""Independent flattened-joint-law checks for the E066 finite risk model."""

from fractions import Fraction as Q
from itertools import product
import json
import random


def joint(masses, conditional, target):
    assert all(value >= 0 for value in masses) and sum(masses) == 1
    rows = []
    for fine, (weight, defined) in enumerate(zip(conditional, target)):
        assert len(weight) == len(defined)
        assert all(value >= 0 for value in weight) and sum(weight) == 1
        rows.extend((fine, masses[fine] * local, value) for local, value in zip(weight, defined))
    return tuple(rows)


def direct_risk(rows, guess):
    return sum(mass * (target - guess[fine]) ** 2 for fine, mass, target in rows)


def projection(rows, labels):
    cells = max(labels) + 1
    mass = [Q(0)] * cells
    moment = [Q(0)] * cells
    for fine, weight, target in rows:
        cell = labels[fine]
        mass[cell] += weight
        moment[cell] += weight * target
    return mass, [numerator / denominator if denominator else Q(0)
                  for numerator, denominator in zip(moment, mass)]


def count_checks():
    comparisons = 0
    law_and_coarsening_cases = 0
    equality_cases = 0
    empty_or_null_coarse_cases = 0
    candidates = ((Q(0), Q(0)), (Q(-3, 2), Q(1, 3)), (Q(2), Q(-2)))
    for raw_mass in product(range(3), repeat=3):
        if not sum(raw_mass):
            continue
        masses = [Q(i, sum(raw_mass)) for i in raw_mass]
        for raw_weights in product(range(3), repeat=3):
            conditional = [(Q(j, 2), 1 - Q(j, 2)) for j in raw_weights]
            targets = [(Q(i - j, 3), Q(i + j - 2, 2)) for i, j in zip(raw_mass, raw_weights)]
            atoms = joint(masses, conditional, targets)
            _, fine = projection(atoms, (0, 1, 2))
            fine_risk = direct_risk(atoms, fine)
            for labels in product(range(2), repeat=3):
                coarse_mass, coarse_oracle = projection(atoms, labels)
                if len(coarse_mass) == 1:
                    coarse_mass.append(Q(0))
                    coarse_oracle.append(Q(0))
                assert sum(coarse_mass) == 1
                empty_or_null_coarse_cases += 0 in coarse_mass
                oracle_risk = direct_risk(atoms, [coarse_oracle[c] for c in labels])
                assert oracle_risk >= fine_risk
                for baseline in (*candidates, coarse_oracle):
                    coarse_prediction = [baseline[c] for c in labels]
                    coarse_risk = direct_risk(atoms, coarse_prediction)
                    displacement = sum(w * (fine[f] - coarse_prediction[f]) ** 2
                                       for f, w in enumerate(masses))
                    assert coarse_risk - fine_risk == displacement >= 0
                    agreement = all(masses[f] == 0 or fine[f] == coarse_prediction[f]
                                    for f in range(3))
                    assert (coarse_risk == fine_risk) == agreement
                    assert coarse_risk - oracle_risk == sum(
                        coarse_mass[c] * (coarse_oracle[c] - baseline[c]) ** 2 for c in range(2))
                    equality_cases += agreement
                    comparisons += 1
                law_and_coarsening_cases += 1

    two_point_zero_class = joint([Q(1), Q(0)], [[Q(1)], [Q(1)]], [[Q(0)], [Q(17)]])
    assert direct_risk(two_point_zero_class, [Q(0), Q(100)]) == 0
    assert direct_risk(two_point_zero_class, [Q(1), Q(17)]) == 1
    return {"law_coarsening_combinations": law_and_coarsening_cases,
            "weighted_decomposition_comparisons": comparisons, "zero_excess_cases": equality_cases,
            "cases_with_empty_or_zero_mass_coarse_fibers": empty_or_null_coarse_cases,
            "zero_mass_irrelevance_witness": True}


def noise_checks():
    seeded = random.Random(66024023)
    comparisons = 0
    for _ in range(512):
        masses = [Q(1, 5), Q(0), Q(4, 5)]
        probability = [Q(seeded.randrange(7), 6) for _ in masses]
        conditional = [(p, 1 - p) for p in probability]
        signal = [(Q(seeded.randrange(-12, 13), 3), Q(seeded.randrange(-12, 13), 7)) for _ in masses]
        left, right = [Q(seeded.randrange(1, 15), 4) for _ in range(2)]
        noise = ((right / (left + right), -left), (left / (left + right), right))
        assert sum(w for w, _ in noise) == 1
        assert sum(w * y for w, y in noise) == 0
        variance = sum(w * y * y for w, y in noise)
        plain = joint(masses, conditional, signal)
        product_law = tuple((f, w * p, y + eps) for f, w, y in plain for p, eps in noise)
        for pred in ([Q(0)] * 3, [Q(seeded.randrange(-4, 5)) for _ in masses]):
            assert direct_risk(product_law, pred) - direct_risk(plain, pred) == variance
            comparisons += 1

    # Marginal zero mean is insufficient when the same noise is tied to observed information.
    signal = ((0, Q(1, 2), Q(-1)), (1, Q(1, 2), Q(1)))
    correlated = tuple((f, w, 2 * y) for f, w, y in signal)
    mean_zero = sum(w * y for _, w, y in signal) == 0
    assert mean_zero
    assert (direct_risk(correlated, [Q(0), Q(0)]) - direct_risk(signal, [Q(0), Q(0)])) != (
        direct_risk(correlated, [Q(-1), Q(1)]) - direct_risk(signal, [Q(-1), Q(1)]))
    return {"independent_mean_zero_laws": 512, "risk_comparisons": comparisons,
            "correlated_noise_breaks_common_variance_control": True}


def counterexamples():
    signs = (-1, 1)
    draws = tuple((f, Q(1, 4), Q(sign + hidden))
                  for f, sign in enumerate(signs) for hidden in signs)

    def readout(enabled, bank):
        bank_value = [2 * sign if bank and enabled else 0 for sign in signs]
        prediction = [Q(sign + 0 * value) for sign, value in zip(signs, bank_value)]
        return bank_value, prediction

    enabled_bank, bank_adapted = readout(True, True)
    disabled_bank, bank_clamped = readout(False, True)
    _, dot_adapted = readout(False, False)
    static = [Q(0), Q(0)]
    static_risk = direct_risk(draws, static)
    bank_risk, dot_risk = direct_risk(draws, bank_adapted), direct_risk(draws, dot_adapted)
    assert enabled_bank != disabled_bank
    assert 0 < static_risk - bank_risk == static_risk - dot_risk == 1
    assert direct_risk(draws, bank_clamped) == bank_risk == 1

    teacher = tuple(tuple(Q(sign * coefficient) for coefficient in signs) for sign in signs)
    weight = (Q(1, 2), Q(1, 2))
    source = joint(weight, [(Q(1, 4), Q(3, 4))] * 2, teacher)
    shifted = joint(weight, [(Q(3, 4), Q(1, 4))] * 2, teacher)
    _, source_oracle = projection(source, (0, 1))
    _, shifted_oracle = projection(shifted, (0, 1))
    source_order = (direct_risk(source, source_oracle), direct_risk(source, static))
    shifted_order = (direct_risk(shifted, source_oracle), direct_risk(shifted, static))
    shifted_own_best = direct_risk(shifted, shifted_oracle)
    assert source_order == (Q(3, 4), Q(1))
    assert shifted_order == (Q(7, 4), Q(1))
    assert shifted_own_best == source_order[0]
    for guess in product([Q(x, 2) for x in range(-4, 5)], repeat=2):
        assert direct_risk(source, guess) >= source_order[0]
        assert direct_risk(shifted, guess) >= shifted_own_best
    return {"adapted_risk_both_arms": str(bank_risk), "static_risk_both_arms": str(static_risk),
            "gain_difference": "0", "bank_clamp_excess_risk": "0",
            "source_transfer_and_conservative_risks": list(map(str, source_order)),
            "shifted_transfer_and_conservative_risks": list(map(str, shifted_order)),
            "shifted_own_law_oracle_risk": str(shifted_own_best),
            "alternative_prediction_grid_checks": 162}


def main():
    result = {"study": "E066-finite-adapted-squared-risk-decomposition", "synthetic_only": True,
              "exact_weighted_risk": count_checks(), "noise": noise_checks(),
              "controlled_counterexamples": counterexamples()}
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

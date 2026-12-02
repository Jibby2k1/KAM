"""Independent E340 prespecified weighted decision reducer for future sealed development losses."""
from collections import Counter
from math import fsum, isfinite
from random import Random

from source_e340 import need

NATIVE = "native_teacher"
BALANCED = "balanced"
REVERSED = "reversed"
ARMS = (NATIVE, BALANCED, REVERSED)


def data_number(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def finite_matrix(table, count, cols):
    structure = {tuple, list}
    return (type(table) in structure and len(table) == count
            and all(type(row) in structure and len(row) == cols
                    and all(data_number(val) for val in row) for row in table))


def percentile(values, fraction):
    ordered = sorted(values)
    location = (len(ordered) - 1) * fraction
    left = int(location)
    right = min(left + 1, len(ordered) - 1)
    residual = location - left
    return (1 - residual) * ordered[left] + residual * ordered[right]


def weights(size, draws, seed):
    generator = Random(seed)
    for _ in range(draws):
        yield tuple(sorted(Counter(generator.randrange(size) for _ in range(size)).items()))


def block_r2(errs, denoms, weight):
    total_denominator = [fsum(denoms[i][b] * count for i, count in weight) for b in (0, 1)]
    need(all(value > 0 for value in total_denominator), "weighted_teacher_null_block_energy_vanished")
    return {
        arm: {seed: tuple(1 - fsum(groups[i][b] * count for i, count in weight) / total_denominator[b]
                          for b in (0, 1))
              for seed, groups in by_seed.items()}
        for arm, by_seed in errs.items()
    }


def paired_differences(point, comparator, seeds):
    return {seed: min(point[BALANCED][seed]) - min(point[comparator][seed]) for seed in seeds}


def episode_delta(causal_losses, seeds):
    return [fsum(causal_losses[BALANCED][seed][row] - causal_losses[NATIVE][seed][row]
                for seed in seeds) / len(seeds)
            for row in range(len(causal_losses[NATIVE][seeds[0]]))]


def reduce_architecture(errs, denoms, causal, lock):
    seeds, count = lock["seeds"], lock["assessment_groups"]
    draws, causal_n = lock["bootstrap_draws"], lock["causal_development_episodes"]
    need(set(errs) == set(causal) == set(ARMS) and finite_matrix(denoms, count, 2)
         and all(set(by_seed) == set(seeds) and all(finite_matrix(x, count, 2) for x in by_seed.values())
                 for by_seed in errs.values())
         and all(set(by_seed) == set(seeds) and all(
             type(values) in (tuple, list) and len(values) == causal_n and all(data_number(x) for x in values)
             for values in by_seed.values()) for by_seed in causal.values()), "development_reducer_scope_changed")
    full = tuple((i, 1) for i in range(count))
    observed = block_r2(errs, denoms, full)
    controls = (NATIVE, REVERSED)
    distributions = {label: [] for label in controls}
    for draw in weights(count, draws, lock["bootstrap_seed"]):
        estimate = block_r2(errs, denoms, draw)
        for label in controls:
            distributions[label].append(fsum(paired_differences(estimate, label, seeds).values()) / len(seeds))
    gates = lock["thresholds"]
    threshold, sign_min, per_fit = (gates[k] for k in ("primary_gain", "min_favorable_seeds", "both_blocks_min"))
    tests, signs = {}, {}
    for label in controls:
        differences = paired_differences(observed, label, seeds)
        favorable = {seed for seed, value in differences.items() if value > 0}
        point = fsum(differences.values()) / len(seeds)
        interval = [percentile(distributions[label], fraction) for fraction in (.025, .975)]
        tests[label] = {
            "point_gain": point, "conditional_fixed_seed_paired_interval_95": interval,
            "seed_differences": {str(k): v for k, v in differences.items()},
            "strictly_favorable_seeds": len(favorable),
            "passes": point >= threshold and interval[0] > 0 and len(favorable) >= sign_min,
        }
        signs[label] = favorable

    competent = {seed for seed in seeds if min(observed[BALANCED][seed]) >= per_fit}
    same = competent.intersection(*signs.values())
    causal_delta = episode_delta(causal, seeds)
    window = [fsum(causal_delta[i] * multiplicity for i, multiplicity in draw) / causal_n
              for draw in weights(causal_n, draws, lock["causal_bootstrap_seed"])]
    upper = percentile(window, .95)
    causal_pass = upper <= gates["causal_noninferiority_margin"]
    return {
        "primary_matched_seed_comparisons": tests,
        "absolute_block_r2_by_arm_and_seed": {arm: {str(seed): list(r2) for seed, r2 in values.items()}
                                               for arm, values in observed.items()},
        "same_seed_positive_both_and_competent_count": len(same),
        "dual_block_competent_count_balanced": len(competent),
        "causal_late_nmse": {
            "scope": "paired whole episode; fixed training seeds",
            "balanced_minus_native_mean": fsum(causal_delta) / causal_n,
            "one_sided_upper_95": upper, "passes": causal_pass,
            "absolute_by_arm_by_seed": {arm: {str(seed): fsum(items) / causal_n for seed, items in by_seed.items()}
                                         for arm, by_seed in causal.items()},
        },
        "passes_development_only": all(t["passes"] for t in tests.values()) and len(same) >= sign_min and causal_pass,
        "parent_held_roles_changed": False,
    }

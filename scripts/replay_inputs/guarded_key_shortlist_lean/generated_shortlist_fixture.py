"""Generated CPU checks for the real-valued attention shortlist bound."""

from math import exp, fsum, hypot, isclose
from random import Random
import json


def partition(scores, indices):
    return fsum(exp(scores[index]) for index in indices)


def dot(left, right):
    return fsum(a * b for a, b in zip(left, right, strict=True))


def distance(left, right):
    return hypot(*(a - b for a, b in zip(left, right, strict=True)))


def blend(gate, original, target):
    weighted = tuple((1 - gate) * a + gate * b for a, b in zip(original, target, strict=True))
    norm = hypot(*weighted)
    if norm == 0:
        return original
    return tuple(hypot(*original) / norm * value for value in weighted)


def read(scores, values, indices):
    total = partition(scores, indices)
    return tuple(fsum(exp(scores[i]) * values[i][j] for i in indices) / total for j in range(3))


def check_regular_rows():
    rng = Random(59027)
    caps = (0.10, 0.25, 0.50)
    accepted = [0] * len(caps)
    bounds_tested = 0
    strong_tolerances = 0
    for trial in range(768):
        query = tuple(rng.gauss(0, 1) for _ in range(6))
        keys = [tuple(rng.gauss(0, 1) for _ in query) for _ in range(9 + trial % 13)]
        targets = [tuple(x / (1 + exp(-x)) for x in key) for key in keys]
        values = [tuple(rng.gauss(0, 1) for _ in range(3)) for _ in keys]
        gate = (-1 if trial % 2 else 1) * (trial % 9) / 40
        before = [dot(query, key) for key in keys]
        after = [dot(query, blend(gate, a, b)) for a, b in zip(keys, targets, strict=True)]
        all_indices = range(len(keys))
        keep = sorted(all_indices, key=lambda i: (-before[i], i))[:4]
        drop = [i for i in all_indices if i not in keep]
        kept_radius = max(distance(keys[i], targets[i]) for i in keep)
        omitted_radius = max(distance(keys[i], targets[i]) for i in drop)
        old_odds = partition(before, drop) / partition(before, keep)
        exponent = hypot(*query) * 2 * abs(gate) * (kept_radius + omitted_radius)
        upper_odds = exp(exponent) * old_odds
        upper_mass = upper_odds / (1 + upper_odds)
        moved_mass = partition(after, drop) / partition(after, all_indices)
        kept_read = read(after, values, keep)
        dropped_read = read(after, values, drop)
        dense_read = read(after, values, all_indices)
        observed_read_change = distance(dense_read, kept_read)
        distance_of_reads = distance(dropped_read, kept_read)
        assert moved_mass <= upper_mass + 1e-14
        assert isclose(observed_read_change, moved_mass * distance_of_reads, abs_tol=1e-14)
        assert observed_read_change <= upper_mass * distance_of_reads + 1e-14
        assert all(isclose(hypot(*orig), hypot(*blend(gate, orig, target)), abs_tol=1e-14)
                   for orig, target in zip(keys, targets, strict=True))
        bounds_tested += 1
        strong_tolerances += upper_mass - moved_mass > 0.10
        for n, cap in enumerate(caps):
            via_odds = upper_odds <= cap / (1 - cap)
            assert via_odds == (upper_mass <= cap)
            if via_odds:
                assert moved_mass <= cap + 1e-14
                accepted[n] += 1
    return bounds_tested, strong_tolerances, dict(zip(map(str, caps), accepted, strict=True))


def check_group_examples():
    kept, dropped = (0, 1), (2, 3)
    scores = (3.0, 2.5, 1.0, -2.5)
    old = partition(scores, dropped) / partition(scores, kept)
    for lo, hi in ((-0.25, 0.5), (2.5, 2.0), (5.0, 5.0), (-1.0, -4.0)):
        after = tuple(score + (lo if i in kept else hi) for i, score in enumerate(scores))
        odds = partition(after, dropped) / partition(after, kept)
        assert isclose(odds, exp(hi - lo) * old, rel_tol=1e-14)
    assert partition(scores, ()) == 0
    return 4


def main():
    rows, loose, coverage = check_regular_rows()
    entry = {
        'active_drop_group_extremizers_checked': check_group_examples(),
        'empty_drop_mass_is_zero': True,
        'generated_norm_restored_rows_checked': rows,
        'illustrative_certificates_accepted_by_tail_mass_cap': coverage,
        'illustrative_rows_with_bound_slack_over_0.10': loose,
        'tested_with_fixed_query_keys_values_and_group_support': True,
    }
    print(json.dumps(entry, sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
    main()

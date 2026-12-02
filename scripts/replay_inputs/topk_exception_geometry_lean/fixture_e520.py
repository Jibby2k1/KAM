"""Check stable top-k and exception formulas by independently enumerating ranks."""

from fractions import Fraction
from itertools import combinations, product
import json


def cases():
    checked_completions = perturbations = complete_with_exceptions = 0
    for count in range(1, 6):
        candidates = tuple(range(count))
        all_keys = set(candidates)
        for scores in product((-1, 0, 1), repeat=count):
            native = sorted(candidates, key=lambda i: (-scores[i], i))
            perturbed = sorted(candidates, key=lambda i: -(scores[i] - Fraction(i, count + 1)))
            assert native == perturbed
            perturbations += 1
            before = {item: index for index, item in enumerate(native)}
            for gold_size in range(1, count + 1):
                for indices in combinations(candidates, gold_size):
                    gold = set(indices)
                    bad = {
                        item for item in all_keys - gold
                        if any((scores[item], -item) > (scores[positive], -positive) for positive in gold)
                    }
                    minimal = gold_size + len(bad)
                    assert max(before[item] + 1 for item in gold) == minimal
                    for k in range(count + 2):
                        actual = gold.issubset(native[:k])
                        assert actual == (minimal <= k)
                        checked_completions += 1
                        complete_with_exceptions += actual and bool(bad)

    return {
        'candidate_score_lattices': perturbations,
        'stable_completion_cases': checked_completions,
        'stable_complete_even_with_background_ahead': complete_with_exceptions,
        'native_source_used': False,
    }


if __name__ == '__main__':
    print(json.dumps(cases(), sort_keys=True))

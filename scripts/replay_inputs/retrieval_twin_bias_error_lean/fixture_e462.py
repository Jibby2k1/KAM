"""Independent exact-rational checks for estimated shared-key centering."""
from fractions import Fraction
from itertools import permutations, product
import json


def fixture():
    profiles = tuple(product((-1, 0, 1), repeat=3))
    oriented_pairs = tuple(permutations(range(3), 2))
    verified = sign_positive = sign_tied = sign_negative = 0
    for first, second, estimate in product(profiles, repeat=3):
        midpoint = tuple(Fraction(x + y, 2) for x, y in zip(first, second, strict=True))
        error = tuple(x - y for x, y in zip(midpoint, estimate, strict=True))
        half_span = (max(error) - min(error)) / 2
        gauge = (max(error) + min(error)) / 2
        assert max(abs(e - gauge) for e in error) == half_span
        for alternative in (-2, -1, 0, 1, 2):
            assert max(abs(e - alternative) for e in error) >= half_span
        for a, b in oriented_pairs:
            margin_1 = (first[a] - estimate[a]) - (first[b] - estimate[b])
            margin_2 = (second[b] - estimate[b]) - (second[a] - estimate[a])
            floor = min(margin_1, margin_2)
            gap = Fraction((first[a] - second[a]) - (first[b] - second[b]), 2)
            error_difference = abs(error[a] - error[b])
            assert floor == gap - error_difference
            assert (margin_1 > 0 and margin_2 > 0) == (error_difference < gap)
            assert error_difference <= 2 * half_span
            assert gap != 0 or floor <= 0
            verified += 1
            sign_positive += floor > 0
            sign_tied += floor == 0
            sign_negative += floor < 0
    for margin in range(-3, 4):
        for epsilon in map(Fraction, range(4)):
            first, second = (margin, 0), (-margin, 0)
            shift = (epsilon, -epsilon)
            got = min(first[0] - shift[0] - first[1] + shift[1],
                      second[1] - shift[1] - second[0] + shift[0])
            assert got == margin - 2 * epsilon
    return {
        "generated_only": True,
        "profiles": len(profiles) ** 3,
        "exact_oriented_pair_floors": verified,
        "positive": sign_positive,
        "ties": sign_tied,
        "negative": sign_negative,
        "exact_sharp_two_key_penalties": 28,
    }


if __name__ == "__main__":
    print(json.dumps(fixture(), sort_keys=True, separators=(",", ":")))

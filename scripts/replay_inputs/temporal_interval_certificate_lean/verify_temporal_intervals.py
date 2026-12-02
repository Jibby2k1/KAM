"""Enumerate exactly which retained versions can win under bounded clocks."""

from itertools import combinations, combinations_with_replacement, product
import json


def winner(rows, clocks, cutoff):
    return max((rank for rank, time in zip(rows, clocks) if time <= cutoff), default=None)


def direct_certificate(rows, low, high, cutoff):
    highest_certain = winner(rows, high, cutoff)
    if winner(rows, low, cutoff) != highest_certain:
        return "ambiguous"
    return highest_certain


def assert_consensus(candidates, predicted):
    expected = "ambiguous" if len(candidates) > 1 else next(iter(candidates))
    assert predicted == expected


def main():
    intervals = tuple(combinations_with_replacement(range(-1, 2), 2))
    arbitrary_cases = absence_cases = certain_cases = ambiguous_cases = pair_cases = stable_cases = 0
    for size in range(5):
        rows = (2, 5, 7, 11)[:size]
        for choices in product(intervals, repeat=size):
            low = tuple(a for a, _ in choices)
            high = tuple(b for _, b in choices)
            clocks = list(product(*(range(a, b + 1) for a, b in choices)))
            for cutoff in range(-2, 3):
                actual = {winner(rows, clock, cutoff) for clock in clocks}
                outcome = direct_certificate(rows, low, high, cutoff)
                assert_consensus(actual, outcome)
                for i, row in enumerate(rows):
                    single = high[i] <= cutoff and all(a > cutoff for r, a in zip(rows, low) if r > row)
                    assert single == (actual == {row})
                absence_cases += outcome is None
                certain_cases += isinstance(outcome, int)
                ambiguous_cases += outcome == "ambiguous"
                arbitrary_cases += 1
            for left, right in combinations(range(-2, 3), 2):
                for clock in clocks:
                    first, last = winner(rows, clock, left), winner(rows, clock, right)
                    if first is not None and last is not None:
                        assert first <= last
                        if first != last:
                            assert not any(all(winner(rows, clock, t) == rank for t in (left, right))
                                           for rank in rows)
                        pair_cases += 1
                    if first is not None and first == last and any(
                        rank > first and opening > right for rank, opening in zip(rows, low)
                    ):
                        assert max(rows) != first
                        stable_cases += 1

    offsets_checked = 0
    for size in range(4):
        rows = (2, 5, 7)[:size]
        for civil in product(range(-1, 3), repeat=size):
            for lower, upper in combinations_with_replacement(range(-2, 3), 2):
                early = [stamp - upper for stamp in civil]
                late = [stamp - lower for stamp in civil]
                for cutoff in range(-2, 4):
                    actual = {winner(rows, [stamp - shift for stamp in civil], cutoff)
                              for shift in range(lower, upper + 1)}
                    assert_consensus(actual, direct_certificate(rows, early, late, cutoff))
                    offsets_checked += 1

    # These worlds attain each coordinate extreme without admitting either joint extreme.
    correlated = ((-1, 1, 2), (-1, 2, 1), (0, 1, 1))
    ranks = (2, 5, 7)
    lower = tuple(min(row) for row in zip(*correlated))
    upper = tuple(max(row) for row in zip(*correlated))
    assert lower not in correlated and upper not in correlated
    for cutoff in range(-2, 4):
        assert_consensus({winner(ranks, clock, cutoff) for clock in correlated},
                         direct_certificate(ranks, lower, upper, cutoff))
    # Wider conservative intervals may refuse a stable world when an extra endpoint is unrealizable.
    assert winner((2, 5), (-1, 1), 0) == 2
    assert direct_certificate((2, 5), (-1, 0), (-1, 1), 0) == "ambiguous"
    print(json.dumps({
        "status": "verified_bounded_retained_version_fixture",
        "bounded_clock_cases": arbitrary_cases,
        "robust_absence_cases": absence_cases,
        "robust_winner_cases": certain_cases,
        "ambiguous_cases": ambiguous_cases,
        "typed_cutoff_pair_checks": pair_cases,
        "controlled_stable_witness_checks": stable_cases,
        "shared_offset_cases": offsets_checked,
        "correlated_marginal_extreme_cutoffs": 6,
        "conservative_overwide_interval_witnesses": 1,
    }, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

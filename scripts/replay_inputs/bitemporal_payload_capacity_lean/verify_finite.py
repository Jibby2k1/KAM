"""Exhaust source histories and score each original-row subset with direct latest lookup."""

from itertools import combinations, product


CLOCKS = (-2, -1, 0, 1, 2, 3)
RECORDS = tuple(product((-1, 0, 2), (10, 20)))


def subsets(n):
    for size in range(n + 1):
        yield from combinations(range(n), size)


def lookup(rows, subset, cutoff, known):
    eligible = [i for i in subset if i < cutoff and rows[i][0] <= known]
    return rows[max(eligible)][1] if eligible else None


def main():
    checked_histories = checked_subsets = checked_monotone = 0
    for n in range(6):
        alternatives = tuple(subsets(n))
        full = tuple(range(n))
        queries = tuple(product(range(n + 1), CLOCKS))
        for rows in product(RECORDS, repeat=n):
            values = tuple(lookup(rows, full, p, k) for p, k in queries)
            witnesses = frozenset(i for i, (arrived, payload) in enumerate(rows)
                                  if any(arrived <= k and payload != lookup(rows, full, i, k)
                                         for k in CLOCKS))
            critical = frozenset(t for t, _ in rows)
            assert witnesses == frozenset(i for i, (arrived, payload) in enumerate(rows)
                                          if any(arrived <= k and payload != lookup(rows, full, i, k)
                                                 for k in critical))
            assert witnesses == frozenset(i for i in full
                                          if any(lookup(rows, full, i, k) != lookup(rows, full, i + 1, k)
                                                 for k in CLOCKS))
            exact_sets = []
            for kept in alternatives:
                exact = tuple(lookup(rows, kept, p, k) for p, k in queries) == values
                assert exact == witnesses.issubset(kept)
                if exact:
                    exact_sets.append(kept)
            minimum = min(map(len, exact_sets))
            assert [s for s in exact_sets if len(s) == minimum] == [tuple(sorted(witnesses))]
            if all(x[0] <= y[0] for x, y in zip(rows, rows[1:])):
                assert witnesses == frozenset(i for i in full if i == 0 or rows[i - 1][1] != rows[i][1])
                checked_monotone += 1
            checked_histories += 1
            checked_subsets += len(alternatives)

    reverse_same_payload = ((2, 10), (-1, 10))
    assert lookup(reverse_same_payload, (0, 1), 1, -1) is None
    assert lookup(reverse_same_payload, (0, 1), 2, -1) == 10
    assert lookup(reverse_same_payload, (0,), 2, -1) is None
    assert lookup(reverse_same_payload, (1,), 1, 2) is None
    assert lookup(reverse_same_payload, (0, 1), 1, 2) == 10
    delayed_rival = ((0, 10), (2, 20), (0, 10))
    assert lookup(delayed_rival, (0, 1), 2, 0) == 10
    assert lookup(delayed_rival, (0, 1), 2, 2) == 20
    assert lookup(delayed_rival, (0, 1, 2), 3, 2) == 10

    assert (checked_histories, checked_subsets) == (9331, 271453)
    print(f"Checked {checked_histories:,} histories, {checked_subsets:,} immutable subsets "
          f"and {checked_monotone:,} monotone-arrival reductions.")


if __name__ == "__main__":
    main()

"""Independent exhaustive enumeration on a small constructed row bank."""

from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Record:
    key: str
    issued: int
    tie_id: int
    payload: int


def subsets(sequence):
    for size in range(len(sequence) + 1):
        yield from combinations(sequence, size)


def lookup(rows, query):
    key, time = query
    candidates = [row for row in rows if row.key == key and row.issued <= time]
    ordered = sorted(candidates, key=lambda row: (row.issued, row.tie_id))
    return ordered[-1] if ordered else None


def minimal_retention(rows, queries, transform, reference):
    winning_subsets = [frozenset(x) for x in rows
                       if tuple(transform(query, x) for query in queries) == reference]
    smallest = min(map(len, winning_subsets))
    return winning_subsets, [x for x in winning_subsets if len(x) == smallest]


def main():
    first_a = Record("A", 2, 4, 31)
    tied_out = Record("A", 5, 1, 47)
    last_a = Record("A", 5, 3, 48)
    first_b = Record("B", 1, 1, 70)
    last_b = Record("B", 9, 1, 70)
    bank = (tied_out, last_b, first_a, last_a, first_b)
    queries = (("A", 1), ("A", 4), ("A", 5), ("B", 1), ("B", 8), ("B", 9), ("C", 100))
    assert lookup(bank, ("A", 5)) == last_a
    assert first_a.tie_id > last_a.tie_id
    assert lookup(bank, ("A", 1)) is None

    trials = 0
    for source in subsets(bank):
        candidates = tuple(subsets(source))
        for panel in subsets(queries):
            reference = tuple(lookup(source, query) for query in panel)
            assert reference == tuple(lookup(reversed(source), query) for query in panel)
            required = frozenset(row for row in reference if row is not None)
            feasible, smallest = minimal_retention(candidates, panel, lambda q, s: lookup(s, q), reference)
            assert all((frozenset(x) in feasible) == required.issubset(x) for x in candidates)
            assert smallest == [required]
            for budget in range(len(source) + 1):
                assert any(len(candidate) <= budget for candidate in feasible) == (len(required) <= budget)
            trials += len(candidates)

    def payload(row):
        return row.payload if row is not None else None

    ref_values = tuple(payload(lookup(bank, query)) for query in queries)
    _, value_minima = minimal_retention(tuple(subsets(bank)), queries,
                                        lambda query, rows: payload(lookup(rows, query)), ref_values)
    assert value_minima == [frozenset((first_a, last_a, first_b))]
    assert {lookup(bank, query) for query in queries} - {None} == {first_a, last_a, first_b, last_b}
    print(f"Checked {trials:,} bank/query/shortlist combinations. "
          "The full fixture requires four support rows and three payload rows.")


if __name__ == "__main__":
    main()

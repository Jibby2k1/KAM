"""Check the minimum retention characterization against a direct finite oracle."""

from itertools import combinations, product


def all_subsets(indices):
    for size in range(len(indices) + 1):
        yield from combinations(indices, size)


def read(history, retention, cutoff):
    eligible = [i for i in retention if i < cutoff]
    return history[max(eligible)] if eligible else None


def main():
    histories_checked = 0
    subsets_checked = 0
    for width in range(8):
        subsets = tuple(all_subsets(tuple(range(width))))
        for history in product(("A", "B", "C"), repeat=width):
            full = (None, *history)
            run_starts = frozenset(i for i, value in enumerate(history)
                                   if i == 0 or value != history[i - 1])
            first_success = None
            minimum_count = 0
            for retained in subsets:
                result = tuple(read(history, retained, cutoff) for cutoff in range(width + 1))
                exact = result == full
                assert exact == run_starts.issubset(retained)
                if exact and first_success is None:
                    first_success = retained
                if exact and len(retained) == len(first_success):
                    minimum_count += 1
            assert first_success == tuple(sorted(run_starts)) and minimum_count == 1
            histories_checked += 1
            subsets_checked += len(subsets)

    witness = ("A", "B", "A")
    assert read(witness, (1, 2), 1) is None
    assert read(witness, (0, 2), 2) == "A"
    assert read(witness, (0, 1), 3) == "B"
    assert tuple(read(witness, (0, 1, 2), n) for n in range(4)) == (None, *witness)
    assert (histories_checked, subsets_checked) == (3280, 335923)
    print(f"Exhausted {histories_checked:,} histories and {subsets_checked:,} original-row subsets. "
          "All three rows of the recurrent A/B/A payload history are necessary.")


if __name__ == "__main__":
    main()

"""Invented metadata safeguards for exact veto boundaries, maximum packs and shared order."""

from dataclasses import replace
from hashlib import sha256
from itertools import combinations, product

import positional_pack as subject


def fails(operation, fragment, exception=ValueError):
    try:
        operation()
    except exception as error:
        assert fragment in str(error), str(error)
        return error
    raise AssertionError(f"expected refusal containing {fragment!r}")


def brute_mask(length, width, spans, occurrences):
    return bytes(not (any(s < hi and lo < s + width for lo, hi in spans)
                      or any(s <= lo and hi <= s + width for lo, hi in occurrences))
                 for s in range(max(0, length - width + 1)))


def fixture_veto():
    assert subject.legal_start_mask(9, 3, consumed_spans=[(3, 6)]).words == b"\x01\x00\x00\x00\x00\x00\x01"
    assert subject.legal_start_mask(9, 3, forbidden_occurrences=[(3, 5)]).words == b"\x01\x01\x00\x00\x01\x01\x01"
    assert subject.legal_start_mask(9, 3, forbidden_occurrences=[(2, 6)]).words == b"\x01" * 7
    assert subject.legal_start_mask(2, 3, consumed_spans=[(0, 2)]).words == b""
    for length in range(1, 10):
        intervals = tuple(combinations(range(length + 1), 2))
        for width in range(1, length + 2):
            for consumed, occurrence in product(intervals, repeat=2):
                span_roster, occurrence_roster = (consumed, (0, 1), consumed), (occurrence, (0, 1))
                actual = subject.legal_start_mask(length, width, consumed_spans=span_roster,
                                                  forbidden_occurrences=occurrence_roster)
                assert actual.words == brute_mask(length, width, span_roster, occurrence_roster)
                assert actual == subject.legal_start_mask(length, width, consumed_spans=reversed(span_roster),
                                                           forbidden_occurrences=reversed(occurrence_roster))

    fails(lambda: subject.legal_start_mask(5, 0), "window width")
    fails(lambda: subject.legal_start_mask(True), "stream length")
    fails(lambda: subject.legal_start_mask(0, 3, consumed_spans=((0, 1),)), "outside")
    fails(lambda: subject.legal_start_mask(5, 3, forbidden_occurrences=((2, 2),)), "empty")
    fails(lambda: subject.legal_start_mask(5, 3, forbidden_occurrences=((False, 2),)), "outside")
    fails(lambda: subject.legal_start_mask(5, 3, forbidden_occurrences=((1,),)), "half-open pair")
    fails(lambda: subject.LegalStarts(5, 3, b"\x01\x02\x00"), "byte-valued bit")


def exhaustive_packs(mask):
    admissible = tuple(i for i, bit in enumerate(mask.words) if bit)
    for n in range(len(admissible), -1, -1):
        maximizers = tuple(group for group in combinations(admissible, n)
                           if all(a + mask.width <= b for a, b in zip(group, group[1:])))
        if maximizers:
            return min(maximizers)
    raise AssertionError("empty pack must be allowable")


def fixture_packing():
    for count in range(9):
        for width in range(1, 6):
            for bits in product((0, 1), repeat=count):
                mask = subject.LegalStarts(count + width - 1, width, bytes(bits))
                exact = exhaustive_packs(mask)
                assert subject.earliest_finish(mask) == exact
                assert subject.dynamic_max_count(mask) == len(exact)
    position = subject.legal_start_mask(12, 3, forbidden_occurrences=[(0, 1), (7, 9)])
    assert subject.earliest_finish(position) == (1, 4, 8)


def fixture_plan():
    spec = "42" * 32
    widths = {"wiki": 39, "code": 28, "math": 29}
    masks = {domain: subject.legal_start_mask(length, 3, forbidden_occurrences=[(0, 1)])
             for domain, length in widths.items()}
    plan = subject.shared_plan(masks, admission_spec_sha256=spec, steps=2, width=3)
    assert plan == subject.shared_plan(dict(reversed(tuple(masks.items()))), admission_spec_sha256=spec, steps=2, width=3)
    assert plan.admission_spec_sha256 == spec and plan.width == 3 and plan.steps == 2
    expected_counts, expected_raw = [], b""
    for domain, count, matrix in zip(("wiki", "code", "math"), (4, 2, 2), plan.starts, strict=True):
        # For these invented masks the known maximal pack follows the first legal offset, one.
        possible = list(range(1, widths[domain] - 2, 3))
        expected_counts.append(len(possible))
        ranked = sorted(possible, key=lambda s: (sha256(
            f"kam:live-token:continuation:v1:pack-order:{spec}:{domain}:{s}".encode("ascii")).hexdigest(), s))
        flattened = [s for update in matrix for s in update]
        assert len(matrix) == 2 and all(len(update) == count for update in matrix)
        assert flattened == ranked[:2 * count]
        expected_raw += b"".join(value.to_bytes(8, "little", signed=True) for value in flattened)
    assert plan.capacities == tuple(expected_counts)
    assert plan.start_words() == expected_raw
    assert plan.schedule_sha256 == sha256(expected_raw).hexdigest()
    other = subject.shared_plan(masks, admission_spec_sha256="43" * 32, steps=2, width=3)
    assert other.starts != plan.starts and other.capacities == plan.capacities
    error = fails(lambda: subject.shared_plan(masks, admission_spec_sha256=spec, steps=4, width=3),
                  "wiki", subject.InsufficientCapacity)
    assert error.capacities == dict(zip(subject.DOMAINS, expected_counts, strict=True))
    assert error.required == {"wiki": 16, "code": 8, "math": 8}
    fails(lambda: subject.shared_plan(masks, admission_spec_sha256="DE" * 32, width=3), "lowercase")
    fails(lambda: subject.shared_plan(masks, admission_spec_sha256=spec, width=4), "registered width")
    fails(lambda: subject.shared_plan(masks, admission_spec_sha256=spec, steps=0, width=3), "positive")
    fails(lambda: subject.shared_plan({"wiki": masks["wiki"]}, admission_spec_sha256=spec), "requires exactly")
    fails(lambda: replace(masks["wiki"], length=45), "one byte-valued bit")

    invented_lengths = (620_000, 300_000, 330_000)
    full_masks = {domain: subject.legal_start_mask(length, consumed_spans=[(481, 1500)],
                                                  forbidden_occurrences=[(6000, 6130)])
                  for domain, length in zip(subject.DOMAINS, invented_lengths, strict=True)}
    full = subject.shared_plan(full_masks, admission_spec_sha256=spec)
    assert full.steps == 256 and full.width == 513 and len(full.start_words()) == 256 * 8 * 8
    assert all(len(matrix) == 256 and all(len(row) == count for row in matrix)
               for matrix, count in zip(full.starts, subject.MIXTURE, strict=True))


if __name__ == "__main__":
    fixture_veto()
    fixture_packing()
    fixture_plan()
    print("Invented exact interval vetoes, exhaustive maximum packs and common 4/2/2 ordering passed.")

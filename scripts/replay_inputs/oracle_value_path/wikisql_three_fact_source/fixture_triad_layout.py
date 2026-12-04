"""Exercise the full 24-view layout with the pinned tokenizer and invented tables."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sqlite3

from triad_cells import Triad, _swap, select_triad, w
from triad_layout import (BLOCK, LETTERS, ORDERS, WIDTH_CAP, OffsetIndex, complete_layout, encode, initial_geometry,
                          sender_positions, source_text)
from qualify import TOKENIZER, ordered_cell_edit, verify_world


TARGET, FIRST, SECOND, COLUMN = 7, 16, 18, 1
QUESTION = "Which finding was recorded for the calibration station?"
SELECTED_SCOPE = "Calibration Station"


def reject(operation, message):
    try:
        operation()
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("an invalid generated view was admitted")


def make_table(options, kind, donor_rows=(FIRST, SECOND)):
    raw = {
        "id": "table_invented_sensor_log",
        "header": ["Scope", "Finding", "Status"],
        "types": ["text", kind, "text"],
        "rows": [[f"Monitor {row}", options[0], "steady"] for row in range(19)],
    }
    raw["rows"][TARGET][0] = SELECTED_SCOPE
    for donor, value in zip(donor_rows, options[1:], strict=True):
        raw["rows"][donor][COLUMN] = value
    table = w.Table.parse(raw)
    program = w.supported_program(w.structured({"agg": 0, "sel": COLUMN, "conds": [[0, 0, SELECTED_SCOPE]]}, table), table)
    return table, program


def check_offsets(source, ids, options, order, tokenizer):
    # Compare the optimized index against the original linear overlap definition.
    full = tokenizer.decode(list(ids[1:]), skip_special_tokens=False)
    encoded = tokenizer.encode(full, add_special_tokens=False)
    assert tuple(encoded.ids) == ids[1:]
    index = OffsetIndex(encoded.offsets)
    for part in (source.rows + source.projected_cells):
        start, stop = part
        words = [i + 1 for i, (lo, hi) in enumerate(encoded.offsets) if hi > lo and start < hi and lo < stop]
        assert words and words[-1] - words[0] + 1 == len(words)
        assert index.span_words(part) == (words[0], words[-1] + 1)
    char_start = len(source.text)
    for letter, choice in zip(LETTERS, order, strict=True):
        position = index.boundary(char_start)
        assert ids[position] == tokenizer.token_to_id(letter)
        char_start += len(f"{letter}. {options[choice]}\n")


def fixture_case(tokenizer, options, kind, *, punctuation=False):
    original, program = make_table(options, kind)
    cell_starts, cutoff = initial_geometry(original, program, TARGET, QUESTION, tokenizer)
    rendered = []

    def verify(candidate):
        rendered.append(complete_layout(candidate, QUESTION, tokenizer))
        return True

    selected = select_triad(original, program, cell_starts=cell_starts, evidence_cutoff=cutoff, token_match=verify)
    assert selected is not None and selected.donor_rows == (FIRST, SECOND) and selected.options == options
    assert len(rendered) == 1
    layout, = rendered
    assert len(layout.worlds) == len(layout.expected) == 4
    assert all(len(world) == 6 for world in layout.worlds)
    assert len({ids for world in layout.worlds for ids in world}) == 24
    assert all(len(ids) == layout.width and ids[0] == 128000 and ids[layout.receiver] == 32
               for world in layout.worlds for ids in world)
    assert 0 < layout.question < layout.receiver < layout.width < WIDTH_CAP
    assert layout.evidence[-1] == cutoff and min(layout.evidence) >= BLOCK
    assert min(layout.evidence) % BLOCK == 0 and (max(layout.evidence) + 1) % BLOCK == 0
    assert cell_starts[SECOND] > cell_starts[FIRST] > cutoff
    assert set(layout.evidence) == set(range(min(layout.evidence), cutoff + 1))
    if punctuation:
        assert all(len(tokenizer.encode(option, add_special_tokens=False).ids) > 3 for option in options)

    semantic_worlds = (*selected.worlds, _swap(original, FIRST, SECOND, COLUMN))
    old_counts = Counter(row[COLUMN] for row in original.rows)
    for index, (table, world, expected) in enumerate(zip(semantic_worlds, layout.worlds, layout.expected, strict=True)):
        choice = (0, 1, 2, 0)[index]
        source = source_text(table, QUESTION, COLUMN)
        assert Counter(row[COLUMN] for row in table.rows) == old_counts
        assert table.rows[TARGET][COLUMN] == options[choice]
        with sqlite3.connect(":memory:") as db:
            assert verify_world(db, table, program, TARGET, options[choice])
        assert tuple(order.index(choice) for order in ORDERS) == expected
        for permutation, (order, ids) in enumerate(zip(ORDERS, world, strict=True)):
            assert ids[:layout.receiver] == world[0][:layout.receiver]
            original_ids = layout.worlds[0][permutation]
            assert ids[layout.question:] == original_ids[layout.question:]
            suffix = tokenizer.decode(list(ids[layout.receiver:]), skip_special_tokens=False)
            assert suffix == "".join(f"{letter}. {options[answer]}\n" for letter, answer in zip(LETTERS, order, strict=True)) + "Answer:"
            check_offsets(source, ids, options, order, tokenizer)
            view = encode(source, options, order, tokenizer)
            assert view.ids == ids and view.question == layout.question and view.receiver == layout.receiver
            assert sender_positions(view, TARGET) == layout.evidence
            if index == 0:
                continue
            changed = {n for n, (a, b) in enumerate(zip(original_ids, ids, strict=True)) if a != b}
            expected_rows = ((TARGET, FIRST), (TARGET, SECOND), (FIRST, SECOND))[index - 1]
            touched = [set(range(*view.cell_spans[row])) for row in expected_rows]
            assert len(touched) == 2 and touched[0].isdisjoint(touched[1])
            assert all(changed.intersection(part) for part in touched) and changed <= set.union(*touched)
            if index == 3:
                assert ids[:cutoff + 1] == original_ids[:cutoff + 1]
                assert min(changed) > cutoff
            else:
                assert changed.intersection(layout.evidence) == changed.intersection(touched[0])
                assert min(touched[1]) > cutoff
    return selected, original, program, cell_starts, cutoff


def negative_cases(tokenizer, valid):
    triad, table, program, starts, cutoff = valid
    reject(lambda: complete_layout(triad, f"Where was {triad.options[0]} recorded?", tokenizer), "directly names")
    reject(lambda: complete_layout(triad, QUESTION + "\n", tokenizer), "question is invalid")
    reject(lambda: complete_layout(replace(triad, options=(triad.options[1], triad.options[0], triad.options[2])),
                                   QUESTION, tokenizer), "bound answer roles")
    reject(lambda: complete_layout(replace(triad, options=(triad.options[0], triad.options[0], triad.options[2])),
                                   QUESTION, tokenizer), "distinct")
    reject(lambda: initial_geometry(table, program, 0, QUESTION, tokenizer), "outside non-anchor evidence")
    corrupt = ordered_cell_edit(triad.worlds[1], 0, 2, "stable")
    reject(lambda: complete_layout(replace(triad, worlds=(table, corrupt, triad.worlds[2])), QUESTION, tokenizer),
           "escaped the prescribed table cell edits")

    for left, right in combinations(tuple(range(TARGET + 1, SECOND + 1)), 2):
        if starts[left] > cutoff or starts[right] <= cutoff:
            continue
        early, _ = make_table(triad.options, "text", (left, right))
        fabricated = Triad(TARGET, COLUMN, (left, right), triad.options,
                           (early, _swap(early, TARGET, left, COLUMN), _swap(early, TARGET, right, COLUMN)))
        reject(lambda: complete_layout(fabricated, QUESTION, tokenizer), "can be seen by an evidence sender")
        break
    else:
        raise AssertionError("the generated table did not provide a near-sender failure fixture")

    uneven = ("Lake Érié, North", "Lake Àval, South", "Lake Ória, West")
    divergent, _ = make_table(uneven, "text")
    fabricated = Triad(TARGET, COLUMN, (FIRST, SECOND), uneven,
                       (divergent, _swap(divergent, TARGET, FIRST, COLUMN), _swap(divergent, TARGET, SECOND, COLUMN)))
    reject(lambda: complete_layout(fabricated, QUESTION, tokenizer), "changed token alignment")

    different_spans = ("Red Bay (East)", "Red Bay (West)", "Blue Bay (East)")
    split, _ = make_table(different_spans, "text")
    fabricated = Triad(TARGET, COLUMN, (FIRST, SECOND), different_spans,
                       (split, _swap(split, TARGET, FIRST, COLUMN), _swap(split, TARGET, SECOND, COLUMN)))
    reject(lambda: complete_layout(fabricated, QUESTION, tokenizer), "same changed-token interval")

    nonmonotonic = OffsetIndex([(0, 4), (0, 1), (4, 5)])
    assert nonmonotonic.span_words((2, 3)) == (1, 2) and nonmonotonic.boundary(4) == 3
    reject(lambda: OffsetIndex([(0, 2), (1, 2)]).boundary(1), "crosses")
    reject(lambda: OffsetIndex([(0, 1), (1, 1), (1, 2)]).span_words((0, 2)), "no contiguous")


def main():
    from tokenizers import Tokenizer

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    assert sha256(args.tokenizer.read_bytes()).hexdigest() == TOKENIZER
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    assert tokenizer.token_to_id("<|begin_of_text|>") == 128000
    assert [tokenizer.token_to_id(letter) for letter in LETTERS] == [32, 33, 34]
    simple = fixture_case(tokenizer, ("Alder", "Birch", "Maple"), "text")
    fixture_case(tokenizer, ("Café District (East)", "Café District (West)", "Café District (North)"),
                 "text", punctuation=True)
    fixture_case(tokenizer, ("1,230.50", "3,405.75", "8,901.25"), "real", punctuation=True)
    negative_cases(tokenizer, simple)
    print("Verified 72 generated views with native BOS, A/B/C, token-aligned edits and distinct post-evidence controls.")


if __name__ == "__main__":
    main()

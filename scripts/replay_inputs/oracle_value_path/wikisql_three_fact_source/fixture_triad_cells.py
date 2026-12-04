"""Generated checks for three-world swaps, with no publisher data or model."""

from collections import Counter
from itertools import permutations
import sqlite3

from triad_cells import select_triad, w
from qualify import verify_world


def fixture_table(rows, answer_kind="text"):
    return w.Table.parse({
        "id": "table_generated_triad",
        "header": ["Scope", "Finding", "Sentinel"],
        "types": ["text", answer_kind, "text"],
        "rows": [[scope, value, f"sentinel {number}"] for number, (scope, value) in enumerate(rows)],
    })


def lookup(table, target="O'Reilly"):
    authority = {"agg": 0, "sel": 1, "conds": [[0, 0, target]]}
    return w.supported_program(w.structured(authority, table), table)


def token_offsets(options, world, option_order):
    # Aspen intentionally has two invented tokens despite its matching character width.
    values = [cell for row in world.rows for cell in row] + [options[index] for index in option_order]
    offsets = []
    used = 1
    for value in values:
        offsets.append(used)
        used += 2 if value == "Aspen" else 1
    return tuple(offsets), used + 1


def test_text_swaps():
    original = fixture_table([
        ("earlier donor", "Aspen"),
        ("O'Reilly", "Alder"),
        ("at cutoff", "Cedar"),
        ("first donor", "birch"),
        ("collision with first donor", "BIRCH"),
        ("unsafe option surface", 'O"ak'),
        ("different token count", "Aspen"),
        ("second donor", "Maples"),
        ("collision with original", "ALDER"),
    ])
    program = lookup(original)
    cell_starts = tuple(range(10, 100, 10))
    attempts = []

    def token_match(triad):
        attempts.append(triad.donor_rows)
        for order in permutations(range(3)):
            reference = token_offsets(triad.options, triad.worlds[0], order)
            if any(token_offsets(triad.options, world, order) != reference for world in triad.worlds[1:]):
                return False
        return True

    def select(cutoff, callback=token_match):
        return select_triad(
            original, program, cell_starts=cell_starts, evidence_cutoff=cutoff, token_match=callback,
        )

    triad = select(30)
    assert attempts == [(3, 6), (3, 7)]
    assert triad is not None
    assert triad.worlds[0] is original
    assert triad.target_row == 1 and triad.answer_column == 1
    assert triad.donor_rows == (3, 7)
    assert triad.options == ("Alder", "birch", "Maples")
    assert tuple(map(len, triad.options)) == (5, 5, 6)
    assert select(70) is None
    assert select(30, lambda candidate: False) is None

    with sqlite3.connect(":memory:") as connection:
        for world, answer in zip(triad.worlds, triad.options, strict=True):
            assert verify_world(connection, world, program, triad.target_row, answer)
            assert Counter(w.printable(cell) for row in world.rows for cell in row) == Counter(
                w.printable(cell) for row in original.rows for cell in row
            )
            assert tuple((row[0], row[2]) for row in world.rows) == tuple(
                (row[0], row[2]) for row in original.rows
            )
        assert original.rows[1][1] == "Alder"
        assert triad.worlds[1].rows[3][1] == "Alder"
        assert triad.worlds[2].rows[7][1] == "Alder"


def test_real_swaps():
    table = fixture_table([
        ("O'Reilly", "1.50"),
        ("original collision", "1.50"),
        ("different sign class", "+2.0"),
        ("first donor", "2.00"),
        ("first donor collision", "2.00"),
        ("second donor", "3.75"),
    ], answer_kind="real")
    program = lookup(table)
    triad = select_triad(
        table, program, cell_starts=(1, 5, 9, 13, 17, 21), evidence_cutoff=3,
        token_match=lambda candidate: True,
    )
    assert triad is not None
    assert triad.options == ("1.50", "2.00", "3.75")
    assert triad.donor_rows == (3, 5)
    assert triad.worlds[1].rows[3][1] == "1.50"
    assert triad.worlds[2].rows[5][1] == "1.50"
    with sqlite3.connect(":memory:") as connection:
        for answer, world in zip(triad.options, triad.worlds, strict=True):
            assert verify_world(connection, world, program, triad.target_row, answer)


def test_source_and_geometry_stops():
    table = fixture_table([("target", "Alder"), ("target", "Birch"), ("other", "Maple")])
    starts = (5, 10, 15)
    for target in ("target", "missing"):
        assert select_triad(
            table, lookup(table, target), cell_starts=starts, evidence_cutoff=10,
            token_match=lambda candidate: True,
        ) is None

    table = fixture_table([("target", "Alder"), ("other", "Birch"), ("third", "Maple")])
    program = lookup(table, "target")
    malformed = (
        {"cell_starts": (5, 10), "evidence_cutoff": 9},
        {"cell_starts": (5, 10, 10), "evidence_cutoff": 9},
        {"cell_starts": (5, 10, 15), "evidence_cutoff": 4},
        {"cell_starts": (True, 10, 15), "evidence_cutoff": 9},
    )
    for geometry in malformed:
        try:
            select_triad(table, program, **geometry, token_match=lambda candidate: True)
        except ValueError:
            pass
        else:
            raise AssertionError("unusable source geometry was accepted")

    try:
        select_triad(table, w.Program(0, program.predicates), cell_starts=starts, evidence_cutoff=5,
                     token_match=lambda candidate: True)
    except ValueError:
        pass
    else:
        raise AssertionError("projection also used as a predicate was accepted")

    try:
        select_triad(table, program, cell_starts=starts, evidence_cutoff=5, token_match=lambda candidate: 1)
    except TypeError:
        pass
    else:
        raise AssertionError("a non-bool token verifier result was accepted")


if __name__ == "__main__":
    test_text_swaps()
    test_real_swaps()
    test_source_and_geometry_stops()
    print("Three generated triad fixture groups passed")

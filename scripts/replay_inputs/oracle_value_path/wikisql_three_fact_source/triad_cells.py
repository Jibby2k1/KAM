"""Source-only three-world swaps for a typed singleton WikiSQL lookup."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys


FALLBACK_ROOT = Path(__file__).resolve().parents[1] / "wikisql_fallback"
sys.path.insert(0, str(FALLBACK_ROOT))
from qualify import ordered_cell_edit, surface_class, visible_value, w  # noqa: E402


@dataclass(frozen=True)
class Triad:
    target_row: int
    answer_column: int
    donor_rows: tuple[int, int]
    options: tuple[str, str, str]
    worlds: tuple[w.Table, w.Table, w.Table]


def _typed_matches(table: w.Table, program: w.Program) -> frozenset[int]:
    # The existing evaluator accesses rows by the original column coordinates.
    rows = tuple({
        column: w.comparable(row[column], table.types[column])
        for column, _, _ in program.predicates
    } for row in table.rows)
    return w.direct_matches(rows, program.predicates)


def _swap(table: w.Table, target: int, donor: int, column: int) -> w.Table:
    destination = ordered_cell_edit(table, target, column, table.rows[donor][column])
    return ordered_cell_edit(destination, donor, column, table.rows[target][column])


def _column_inventory(table: w.Table, column: int) -> Counter[tuple[type, str]]:
    # Keep exact visible formatting as well as the native Python storage type.
    return Counter((type(row[column]), str(row[column])) for row in table.rows)


def _verify_swaps(triad: Triad, program: w.Program) -> None:
    original, *alternates = triad.worlds
    column = triad.answer_column
    expected_inventory = _column_inventory(original, column)
    for donor, after, answer in zip(triad.donor_rows, alternates, triad.options[1:], strict=True):
        existing_differences = {
            (row_index, col_index)
            for row_index, (before_row, after_row) in enumerate(
                zip(original.rows, after.rows, strict=True)
            )
            for col_index, (old, new) in enumerate(zip(before_row, after_row, strict=True))
            if (type(old), str(old)) != (type(new), str(new))
        }
        expected_differences = {(triad.target_row, column), (donor, column)}
        if (existing_differences != expected_differences
                or _column_inventory(after, column) != expected_inventory):
            raise RuntimeError("three-world swap changed unexpected cells or answer multiplicities")
        if _typed_matches(after, program) != {triad.target_row}:
            raise RuntimeError("three-world swap changed the row selected by the lookup")
        if w.printable(after.rows[triad.target_row][column]) != answer:
            raise RuntimeError("three-world swap did not place its option in the selected cell")


def select_triad(
    table: w.Table,
    program: w.Program,
    *,
    cell_starts: Sequence[int],
    evidence_cutoff: int,
    token_match: Callable[[Triad], bool],
) -> Triad | None:
    """Return the first eligible triad in native row order, or None.

    Supply a supported E641 Program and the projected cell's first token index
    for every table row in the original layout. The inclusive evidence cutoff
    must cover the original target cell. Both balance cells must start strictly
    after the cutoff. The required token_match callback receives three complete
    immutable worlds in semantic (native, alternate, alternate) order. It must
    verify exact widths and edited spans for the actual renderer and all
    option orders. In particular, the target edit must lie in the registered
    evidence and any token touched by a balancing edit must follow its cutoff.
    This helper checks matching surface class. It does not render a prompt,
    compute token spans, or inspect model scores.
    """
    column = program.column
    predicate_columns = tuple(col for col, _, _ in program.predicates)
    if (type(column) is not int or not 0 <= column < len(table.header)
            or not predicate_columns or column in predicate_columns
            or len(set(predicate_columns)) != len(predicate_columns)):
        raise ValueError("expected a supported lookup projecting a nonpredicate column")
    if (len(cell_starts) != len(table.rows)
            or any(type(position) is not int or position < 0 for position in cell_starts)
            or any(left >= right for left, right in zip(cell_starts, cell_starts[1:]))
            or type(evidence_cutoff) is not int or evidence_cutoff < 0):
        raise ValueError("expected ordered projected-cell token starts and a nonnegative cutoff")

    matches = _typed_matches(table, program)
    if len(matches) != 1:
        return None
    target, = matches
    if cell_starts[target] > evidence_cutoff:
        raise ValueError("evidence cutoff precedes the target cell")

    original = table.rows[target][column]
    if not visible_value(original):
        return None
    kind = table.types[column]
    w.comparable(original, kind)
    original_text = w.printable(original)
    original_key = w.collision_value(original)
    original_surface = surface_class(original_text)

    donors = []
    for index in range(target + 1, len(table.rows)):
        cell = table.rows[index][column]
        if cell_starts[index] <= evidence_cutoff or not visible_value(cell):
            continue
        candidate_text = w.printable(cell)
        if surface_class(candidate_text) != original_surface:
            continue
        try:
            w.comparable(cell, kind)
        except w.Unqualified:
            continue
        option_key = w.collision_value(cell)
        if option_key != original_key:
            donors.append((index, candidate_text, option_key))

    if len({key for _, _, key in donors}) < 2:
        return None
    for first, second in combinations(donors, 2):
        first_row, first_text, first_key = first
        second_row, second_text, second_key = second
        if first_key == second_key:
            continue
        triad = Triad(
            target, column, (first_row, second_row), (original_text, first_text, second_text),
            (table, _swap(table, target, first_row, column), _swap(table, target, second_row, column)),
        )
        accepted = token_match(triad)
        if type(accepted) is not bool:
            raise TypeError("token_match must return a bool")
        if accepted:
            _verify_swaps(triad, program)
            return triad
    return None

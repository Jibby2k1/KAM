#!/usr/bin/env python3
"""Generated-mechanics API for fixed-bank, paired field-role contrasts."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

VIEWS = ((0, 0), (1, 0), (0, 1), (1, 1))


@dataclass(frozen=True)
class RoleUnit:
    identity: str
    subtype: str
    depth: int
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class Cell:
    ordinal: int
    native_rows: tuple[int, ...]
    native_columns: tuple[int, ...]
    nonblank_data: bool
    original_tokens: tuple[int, ...]
    row_unit: str | None
    column_unit: str | None
    row_span: tuple[int, int]
    column_span: tuple[int, int]
    value_span: tuple[int, int]


def require(predicate, failure):
    if not predicate:
        raise ValueError(failure)


def reassignment(units):
    """Whole-role reassignment based only on the full bank's declared units."""
    observed = set()
    groups = defaultdict(list)
    for unit in units:
        require(unit.identity not in observed and unit.tokens and unit.depth >= 0, 'source-role-unit')
        observed.add(unit.identity)
        groups[(unit.subtype, unit.depth, len(unit.tokens))].append(unit)
    replacement = {}
    for group in groups.values():
        group.sort(key=lambda unit: (unit.tokens, unit.identity))
        plurality = max(Counter(unit.tokens for unit in group).values())
        shifted = group[plurality:] + group[:plurality]
        replacement.update({given.identity: donor.tokens for given, donor in zip(group, shifted, strict=True)})
    return replacement


def role_lookup(units):
    return {item.identity: item.tokens for item in units}


def content(tokens, bounds):
    lo, hi = bounds
    return tokens[lo:hi]


def validate_source(cells, row_units, column_units):
    require(tuple(cell.ordinal for cell in cells) == tuple(range(len(cells))), 'native-ordinal-order')
    points = set()
    for cell in cells:
        require(cell.native_rows and cell.native_columns and
                len(set(cell.native_rows)) == len(cell.native_rows) and
                len(set(cell.native_columns)) == len(cell.native_columns) and
                all(type(x) is int and x >= 0 for x in cell.native_rows + cell.native_columns),
                'native-occupancy-shape')
        occupied = {(r, c) for r in cell.native_rows for c in cell.native_columns}
        require(not (points & occupied), 'duplicate-native-physical-site')
        points.update(occupied)
        spans = sorted((cell.row_span, cell.column_span, cell.value_span))
        require(all(0 <= a <= b <= len(cell.original_tokens) for a, b in spans)
                and all(left[1] <= right[0] for left, right in zip(spans, spans[1:])), 'declared-field-spans')
        for units, identity, span in ((row_units, cell.row_unit, cell.row_span),
                                      (column_units, cell.column_unit, cell.column_span)):
            require(identity is None or identity in units, 'unattached-role')
            authored = () if identity is None else units[identity]
            require(content(cell.original_tokens, span) == authored, 'exact-native-role-tokens')
        require(not cell.nonblank_data or bool(content(cell.original_tokens, cell.value_span)), 'data-payload-span')
    return points


def apply_roles(cell, row_tokens, column_tokens):
    tokens = list(cell.original_tokens)
    for (lo, hi), bundle in ((cell.row_span, row_tokens), (cell.column_span, column_tokens)):
        require(len(bundle) == hi - lo, 'role-occupancy-width')
        tokens[lo:hi] = bundle
    return tuple(tokens)


def expected_panel(cells, row_roles, column_roles):
    row_reassigned, column_reassigned = reassignment(row_roles), reassignment(column_roles)
    row, col = role_lookup(row_roles), role_lookup(column_roles)
    validate_source(cells, row, col)
    row_control = (row, row_reassigned)
    column_control = (col, column_reassigned)
    return tuple(tuple((cell.ordinal, apply_roles(cell, row_control[a].get(cell.row_unit, ()),
                                                  column_control[b].get(cell.column_unit, ())))
                       for cell in cells) for a, b in VIEWS)


def check_witness(cells, row_roles, column_roles, observed):
    """Verify complete observed token records, including every unedited position."""
    expected = expected_panel(cells, row_roles, column_roles)
    require(len(observed) == 4, 'complete-linked-views')
    for found, wanted in zip(observed, expected, strict=True):
        require(len(found) == len(cells), 'whole-native-bank-view')
        for (ordinal, tokens), (original, canonical) in zip(found, wanted, strict=True):
            require(ordinal == original, 'physical-candidate-order')
            require(len(tokens) == len(canonical), 'fixed-token-width')
            require(tokens == canonical, 'exact-field-edit-and-outside-span')
    return expected


def check_query_witness(original, observed):
    require(original and len(observed) == 4 and all(view == original for view in observed), 'fixed-native-query')


def original_rival_lanes(cells):
    """Assign native edges without question wording, gold, or scores."""
    output = []
    for anchor in cells:
        row_rivals, column_rivals = [], []
        if anchor.nonblank_data and anchor.row_unit is not None and anchor.column_unit is not None:
            for rival in cells:
                if (rival.ordinal == anchor.ordinal or not rival.nonblank_data or
                        rival.row_unit is None or rival.column_unit is None):
                    continue
                row_overlap = bool(set(anchor.native_rows).intersection(rival.native_rows))
                column_overlap = bool(set(anchor.native_columns).intersection(rival.native_columns))
                if (row_overlap and not column_overlap and anchor.row_unit == rival.row_unit
                        and anchor.column_unit != rival.column_unit and anchor.row_span == rival.row_span):
                    row_rivals.append(rival.ordinal)
                if (column_overlap and not row_overlap and anchor.column_unit == rival.column_unit
                        and anchor.row_unit != rival.row_unit and anchor.column_span == rival.column_span):
                    column_rivals.append(rival.ordinal)
        output.append((tuple(row_rivals), tuple(column_rivals)))
    return tuple(output)


def endpoints_engaged(cells, panel, lanes, gold):
    """Check actual typed input movement before considering any model scores."""
    require(type(gold) is int and 0 <= gold < len(cells), 'native-gold-ordinal')
    same_row, same_column = lanes[gold]
    if not same_row or not same_column:
        return False
    base, row_edit, column_edit, _ = panel

    def changed(i, edit, span):
        return content(base[i][1], span) != content(edit[i][1], span)

    return (changed(gold, row_edit, cells[gold].row_span) and
            changed(gold, column_edit, cells[gold].column_span) and
            any(changed(i, row_edit, cells[i].row_span) for i in same_column) and
            any(changed(i, column_edit, cells[i].column_span) for i in same_row))


def mean(values):
    values = tuple(values)
    require(bool(values), 'nonempty-mean')
    return sum(values, Fraction()) / len(values)


@dataclass(frozen=True)
class MarginContrast:
    observed: tuple[Fraction, Fraction, Fraction, Fraction]
    row_moves: tuple[Fraction, Fraction]
    column_moves: tuple[Fraction, Fraction]
    mixed: Fraction


def margin_contrast(scores, gold, rival):
    states = tuple(Fraction(view[gold]) - Fraction(view[rival]) for view in scores)
    require(len(states) == 4, 'four-scored-views')
    m00, m10, m01, m11 = states
    return MarginContrast(states, (m10 - m00, m11 - m01), (m01 - m00, m11 - m10), m11 - m10 - m01 + m00)


def magnitude(lane, field):
    return mean(abs(value) for margin in lane for value in getattr(margin, field))


def endpoint_report(scores, gold, lanes):
    require(len(scores) == 4 and all(len(view) == len(lanes) for view in scores), 'complete-score-bank')
    require(type(gold) is int and 0 <= gold < len(lanes), 'native-gold-ordinal')
    same_row, same_column = lanes[gold]
    require(same_row and same_column, 'two-observed-rival-lanes')
    row = [margin_contrast(scores, gold, r) for r in same_row]
    column = [margin_contrast(scores, gold, c) for c in same_column]
    return {'mixed_absolute': mean((mean(abs(x.mixed) for x in row), mean(abs(x.mixed) for x in column))),
            'mixed_signed': mean((mean(x.mixed for x in row), mean(x.mixed for x in column))),
            'row_blocked': magnitude(row, 'row_moves'), 'row_enabled': magnitude(column, 'row_moves'),
            'column_blocked': magnitude(column, 'column_moves'), 'column_enabled': magnitude(row, 'column_moves')}


def component_mean(components):
    """An endpoint weights its lanes equally. A source component weights its endpoints equally."""
    require(components and all(components), 'nonempty-component-roster')
    keys = tuple(components[0][0])
    return {key: mean(mean(endpoint[key] for endpoint in comp) for comp in components) for key in keys}

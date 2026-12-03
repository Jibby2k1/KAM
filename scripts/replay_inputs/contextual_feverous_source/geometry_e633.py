"""Role-neutral physical table geometry and visible header context."""
from collections import Counter, defaultdict
from dataclasses import dataclass


AXIS_CAP = 4096
OCCUPANCY_CAP = 65536


class AmbiguousLayout(Exception):
    """The complete content is preserved, but display coordinates are ambiguous."""


@dataclass(frozen=True)
class Rectangle:
    row: int
    row_end: int
    column: int
    column_end: int

    def intersects(self, other):
        return (max(self.row, other.row) < min(self.row_end, other.row_end)
                and max(self.column, other.column) < min(self.column_end, other.column_end))

    def column_overlap(self, other):
        return max(0, min(self.column_end, other.column_end) - max(self.column, other.column))


def rectangle(row, column, cell, total_rows):
    row_end = row + int(cell.row_span)
    column_end = column + int(cell.column_span)
    if row_end > min(total_rows, AXIS_CAP) or column_end > AXIS_CAP:
        raise AmbiguousLayout
    return Rectangle(row, row_end, column, column_end)


def interval_place(rows):
    placed = []
    area = 0
    for i, row in enumerate(rows):
        column = 0
        for cell in row:
            while True:
                covering = [old.column_end for old in placed
                            if old.row <= i < old.row_end and old.column <= column < old.column_end]
                if not covering:
                    break
                column = max(covering)
            current = rectangle(i, column, cell, len(rows))
            area += (current.row_end - i) * (current.column_end - column)
            if area > OCCUPANCY_CAP or any(current.intersects(old) for old in placed):
                raise AmbiguousLayout
            placed.append(current)
            column = current.column_end
    return tuple(placed)


def indexed_place(rows):
    full = defaultdict(set)
    placed = []
    area = 0
    for i, row in enumerate(rows):
        cursor = 0
        for cell in row:
            while cursor in full[i]:
                cursor += 1
            block = rectangle(i, cursor, cell, len(rows))
            width = block.column_end - cursor
            area += (block.row_end - i) * width
            if area > OCCUPANCY_CAP:
                raise AmbiguousLayout
            columns = set(range(cursor, block.column_end))
            for display_row in range(i, block.row_end):
                if not columns.isdisjoint(full[display_row]):
                    raise AmbiguousLayout
                full[display_row].update(columns)
            placed.append(block)
            cursor += width
    return tuple(placed)


def independently_place(rows):
    methods = []
    for implementation in (interval_place, indexed_place):
        try:
            methods.append(implementation(rows))
        except AmbiguousLayout:
            methods.append(None)
    if methods[0] != methods[1]:
        raise ValueError("e633-independent-geometry-disagreement")
    return methods[0]


def scan_headers(positions, headers):
    anchors = []
    for cell in positions:
        preceding = [(-p.column_end, -p.column, ordinal, value) for ordinal, p, value in headers
                     if p.row == cell.row and p.column_end <= cell.column]
        above = [(-p.row_end, -p.column_overlap(cell), ordinal, value) for ordinal, p, value in headers
                 if p.row_end <= cell.row and p.column_overlap(cell)]
        anchors.append((min(preceding)[3] if preceding else "", min(above)[3] if above else ""))
    return tuple(anchors)


def index_headers(positions, headers):
    by_row = defaultdict(list)
    by_column = defaultdict(list)
    values = {}
    for ordinal, block, value in headers:
        values[ordinal] = value
        by_row[block.row].append((block.column_end, block.column, -ordinal))
        for c in range(block.column, block.column_end):
            by_column[c].append((block.row_end, ordinal))

    anchors = []
    for cell in positions:
        previous = max((item for item in by_row[cell.row] if item[0] <= cell.column), default=None)
        overlaps = Counter((end, ordinal) for c in range(cell.column, cell.column_end)
                           for end, ordinal in by_column[c] if end <= cell.row)
        upper = max(((end, count, -ordinal) for (end, ordinal), count in overlaps.items()), default=None)
        anchors.append((values[-previous[2]] if previous else "", values[-upper[2]] if upper else ""))
    return tuple(anchors)


def signatures(rows, normalize):
    cells = [cell for row in rows for cell in row]
    bare = tuple(normalize(cell.value) for cell in cells)
    positions = independently_place(rows)
    if positions is None:
        context = (("", ""),) * len(cells)
    else:
        headers = [(i, block, bare[i]) for i, block in enumerate(positions)
                   if cells[i].header and bare[i]]
        context = scan_headers(positions, headers)
        if context != index_headers(positions, headers):
            raise ValueError("e633-independent-header-agreement")
    full = tuple((value, *anchors) for value, anchors in zip(bare, context))
    typed = tuple((value, cell.header) for value, cell in zip(bare, cells))
    return bare, typed, full, context, positions is None


def eligible_masks(rows, normalize):
    bare, typed, full, anchors, fallback = signatures(rows, normalize)
    masks = []
    for signature in (bare, typed, full):
        counts = Counter(signature)
        masks.append(frozenset(i for i, value in enumerate(signature) if bare[i] and counts[value] == 1))
    if not masks[0] <= masks[1] or not masks[0] <= masks[2]:
        raise ValueError("e633-reference-refinement-violation")
    return tuple(masks), anchors, fallback

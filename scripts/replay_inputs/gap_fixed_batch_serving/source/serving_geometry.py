"""Fixed query grouping and the E209 signed letter scoring rules."""
from collections import defaultdict
from math import exp, log1p


def group_items(width_groups, count):
    pairs = [[None, None] for _ in range(count)]
    widths = [0] * count
    for width, rows in width_groups.items():
        for row in rows:
            index, view = row["id"], row["view"]
            if pairs[index][view] is not None:
                raise ValueError("duplicated frozen view")
            pairs[index][view] = row
            widths[index] = max(widths[index], width)
    by_width = defaultdict(list)
    for index, pair in enumerate(pairs):
        if None in pair:
            raise ValueError("incomplete frozen pair")
        by_width[widths[index]].append((index, tuple(pair)))
    return dict(sorted(by_width.items()))


def work_units(groups, request_count):
    return [(width, records[start:start + request_count])
            for width, records in groups.items()
            for start in range(0, len(records), request_count)]


def materialize_rows(unit, orders, mode):
    if mode == "single":
        return [pair[orders[index]] for index, pair in unit]
    if mode == "mirrored":
        return [row for _, pair in unit for row in pair]
    raise ValueError("unknown serving path")


def decisions(unit, orders, mode, values, offset):
    raw = [(float(z[0]), float(z[1])) for z in values]
    margins = [a - b for a, b in raw]
    if mode == "single":
        scores = [(margin - offset) * (1 - 2 * orders[index])
                  for (index, _), margin in zip(unit, margins, strict=True)]
        return [(index, float(score), [z]) for (index, _), score, z in zip(unit, scores, raw, strict=True)]
    if mode != "mirrored" or len(margins) != 2 * len(unit):
        raise ValueError("mirrored serving lost a view")
    return [(index, (margins[2 * j] - margins[2 * j + 1]) / 2, raw[2 * j:2 * j + 2])
            for j, (index, _) in enumerate(unit)]


def sign(x):
    return (x > 0) - (x < 0)


def nll(signal):
    return max(0.0, -signal) + log1p(exp(-abs(signal)))

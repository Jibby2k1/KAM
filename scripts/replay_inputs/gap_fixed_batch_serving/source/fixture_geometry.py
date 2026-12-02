"""CPU-only adversarial checks independent of the frozen source."""
import json
from itertools import product

from serving_geometry import decisions, group_items, materialize_rows, nll, sign, work_units

rows = {64: [{"id": 2, "view": 1}, {"id": 0, "view": 0}, {"id": 1, "view": 0}],
        128: [{"id": 0, "view": 1}, {"id": 1, "view": 1}, {"id": 2, "view": 0}]}
grouped = group_items(rows, 3)
assert list(grouped) == [128]
assert [u[0][0] for _, u in work_units(grouped, 2)] == [0, 2]
unit = grouped[128]
orders = [1, 0, 1]
assert [r["view"] for r in materialize_rows(unit, orders, "single")] == orders
assert [r["view"] for r in materialize_rows(unit, orders, "mirrored")] == [0, 1] * 3

cases = 0
for signs in product((0, 1), repeat=3):
    for margins in product((-4.0, 0.0, 3.0), repeat=6):
        values = list(zip(margins, (0.0,) * len(margins), strict=True))
        m = decisions(unit, signs, "mirrored", values, 13.0)
        for i, (_, gap, _) in enumerate(m):
            assert gap == (margins[2 * i] - margins[2 * i + 1]) / 2
        selected = [values[2 * i + v] for i, v in enumerate(signs)]
        s = decisions(unit, signs, "single", selected, 0.5)
        assert [x[1] for x in s] == [
            (margins[2 * i + v] - 0.5) * (-1 if v else 1) for i, v in enumerate(signs)
        ]
        cases += 1
for value in (-1000.0, -5.0, 0.0, 5.0, 1000.0):
    assert abs(nll(value) - nll(-value) + value) < 1e-12
assert [sign(x) for x in (-1, 0, 1)] == [-1, 0, 1]
for bad in ({64: [{"id": 0, "view": 0}]},
            {64: [{"id": 0, "view": 0}, {"id": 0, "view": 0}]}):
    try:
        group_items(bad, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete or duplicate frozen views were accepted")
print(json.dumps({"generated_score_grids": cases, "common_width": True, "exact_controls": True}, sort_keys=True))

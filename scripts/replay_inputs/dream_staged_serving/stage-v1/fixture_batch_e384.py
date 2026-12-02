"""Generated transport-free checks of sparse staging, timing census, and ties."""
from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path
import sys

from run_e384 import BATCH, LAYOUTS, alignment, evaluate, exact_logits, lane_summary, p95


class GeneratedBatchReader:
    def __init__(self):
        self.calls = []

    def timed(self, rows, width, mode):
        assert len(rows) == BATCH and width in (64, 128, 256)
        assert all(len(row["tokens"]) <= width and row["mode"] == mode for row in rows)
        unique = len({row["ordinal"] for row in rows})
        assert len({row["ordinal"] for row in rows[:unique]}) == unique
        assert all(row == rows[0] for row in rows[unique:])
        self.calls.append(mode)
        order = [int(x) for x in mode[-3:]]
        output = []
        for row in rows:
            original = row["desired"]
            display = [original[choice] for choice in order]
            output.append(display)
        return output, .02, None


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--policy-stage", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.policy_stage.resolve()))
    import integer_stop_e384 as policy

    assert tuple(policy.VIEW_ORDER) == LAYOUTS
    rows = tuple(range(17))
    table = {}
    for mode in LAYOUTS:
        for i in rows:
            signals = (0., 1., -1.) if i % 2 else (0., 0., 0.)
            width = 64 if i % 3 else 128
            table[i, mode] = width, {"mode": mode, "ordinal": i, "tokens": [0]*width,
                                      "desired": signals}
    using = GeneratedBatchReader()
    full, decisions, clock = evaluate(using, table, "six", rows, policy, Fraction(1), Fraction(1,10))
    ablated, selective, clock_staged = evaluate(using, table, "staged", rows, policy, Fraction(1), Fraction(1,10))
    assert all(results == ((1 if i%2 else 0), 6) for i, results in decisions.items())
    assert all(results == ((1,3) if i%2 else (0,6)) for i, results in selective.items())
    assert all(ablated[i] == full[i][:selective[i][1]] for i in rows)
    assert 6*len(rows) == clock["active_layouts"]
    assert sum(x[1] for x in selective.values()) == clock_staged["active_layouts"]
    assert clock["physical_slots"] == BATCH*clock["forwards"]
    assert clock_staged["physical_slots"] == BATCH*clock_staged["forwards"]
    assert clock_staged["forwards"] < clock["forwards"]
    assert lane_summary([clock])["p95_window_wall_s"] == clock["ready_window_s"]
    assert p95([0.,2.]) == 1.9
    assert alignment("letter-201", (1,2,3)) == (2,3,1)
    assert exact_logits((1.,0.,2.), (1.,0.,2.)) and not exact_logits((1.,0.,2.), (1.,-0.,2.))
    print("E384 generated six/staged batches, compaction, census and exact score parity passed.")


if __name__ == "__main__":
    main()

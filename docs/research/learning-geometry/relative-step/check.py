"""Recompute aggregate decisions from the released per-start metrics."""
import csv
from math import exp, isclose
from pathlib import Path
from statistics import mean


def rows(name):
    with (Path(__file__).parent / name).open(encoding="utf8") as source:
        return list(csv.DictReader(source))


def main():
    scores = rows("held.csv")
    assert len(scores) == 48
    losses = {}
    for r in scores:
        k = (r["panel"], r["architecture"], r["method"], int(r["seed"]))
        assert k not in losses
        losses[k] = float(r["nll"])
        assert isclose(exp(losses[k]), float(r["ppl"]))
    decisions = []
    tests = rows("tests.csv")
    assert len(tests) == 8
    for r in tests:
        p, a = r["panel"], r["architecture"]
        diffs = [losses[p, a, "standard", i] - losses[p, a, "relative", i]
                 for i in range(71000, 71003)]
        assert isclose(mean(diffs), float(r["saving"]), abs_tol=1e-12)
        assert sum(v > 0 for v in diffs) == int(r["positive"])
        passed = mean(diffs) >= 0.005 and min(diffs) > 0 and float(r["low"]) > 0
        assert int(passed) == int(r["pass"])
        if p in ("abstract", "kube"):
            decisions.append(passed)
        print(p, a, round(mean(diffs) * 1000, 3), "millinats per target")
    assert len(decisions) == 4
    print("Shifted-source rule passed" if all(decisions) else "Shifted-source rule failed")


if __name__ == "__main__":
    main()

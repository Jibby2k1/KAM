#!/usr/bin/env python3
"""Apply the predeclared timing and final-accuracy tests to grouped pairs."""

import argparse
from pathlib import Path

from kam_modular_addition_dynamics import digest, read, summary, write


def report(work, output):
    intermediate = work / "grouped-base-summary.json"
    summary(work, intermediate)
    s = read(intermediate)
    assert s["split"] == "grouped"
    outcomes = {}
    for seed, arms in s["results"].items():
        path = work / f"ld-grokking-graph-retry-{seed}.json"
        audit = read(path)
        source = Path(__file__).with_name("kam_modular_addition_graph_retry.py")
        assert audit["source_sha256"] == digest(source)
        assert audit["outcome_sha256"] == s["raw_sha256"][f"ld-grokking-{seed}-K1"]
        assert audit["comparison"]["exact_forward_and_gradients_at_open_gate"]
        s["raw_sha256"][path.stem] = digest(path)
        k, t = (arms[arm] for arm in ("K1", "T1"))
        a, b = (r["first_stable_heldout"] for r in (k, t))
        delta = k["final_test_accuracy"] - t["final_test_accuracy"]
        ratio = a / b if a is not None and b else None
        outcomes[seed] = {"first_stable_ratio": ratio, "final_accuracy_delta": delta,
                          "timing_pass": ratio is not None and ratio <= .8, "quality_pass": delta >= -.01,
                          "actual_time_ratio": k["elapsed_s"] / t["elapsed_s"]}
    values = list(outcomes.values())
    s["primary_gate"] = sum(r["timing_pass"] for r in values) >= 2 and all(r["quality_pass"] for r in values)
    s["decisions_by_seed"] = outcomes
    write(output, s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.work, args.output)

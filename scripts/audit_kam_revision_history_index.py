#!/usr/bin/env python3
"""Exhaustively compare the padded revision tree with a descending scan."""

import argparse
from itertools import product
from pathlib import Path

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from run_kam_vintage_stream import HistoryTree

PROTOCOL = "kam-revision-history-index-exhaustive-v1"
ARRIVALS = (-3, 0, 4)
KNOWLEDGE = (-4, -3, -2, 0, 1, 4, 5)


def audit():
    checks = {}
    for size in range(1, 9):
        comparisons = found = 0
        for times in product(ARRIVALS, repeat=size):
            rows = [(2*i, tick, i) for i, tick in enumerate(times)]
            index = HistoryTree(reversed(rows))
            assert index.vintages == [row[0] for row in rows]
            for publication, known in product(range(-1, 2*size+1), KNOWLEDGE):
                expected = next((row for version, arrived, row in reversed(rows)
                                 if version <= publication and arrived <= known), None)
                actual = index.lookup(publication, known)
                assert actual == expected, (times, publication, known, expected, actual)
                comparisons += 1
                found += actual is not None
        checks[size] = {"queries": comparisons, "available": found, "matches": comparisons}
    return {"protocol": PROTOCOL, "arrival_ticks": ARRIVALS, "knowledge_cutoffs": KNOWLEDGE, "benchmarks": checks,
            "total_queries": sum(row["queries"] for row in checks.values()),
            "source_sha256": digest(Path(__file__).with_name("run_kam_vintage_stream.py"))}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    write_json(args.output, audit())

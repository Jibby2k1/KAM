#!/usr/bin/env python3
"""Check natural revision update views using an independent scan and two indexes."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from audit_kam_natural_data import digest
from benchmark_kam_dynamic_revision_index import OnlineHistory
from benchmark_kam_live_revision_index import ActiveSortedHistory
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

VIEWS = ("before", "after", "sham")
ORDERS = ("archive", "reversed", "arrival")
BUILDERS = (ActiveSortedHistory, OnlineHistory)


def materialize(case, view):
    rows = case["memory_events"].copy()
    for index, arrival in case["arrival_edits"][view]:
        country, month, publication, _, value = rows[index]
        rows[index] = (country, month, publication, arrival, value)
    return rows


def scan(rows, country, month, publication, knowledge):
    candidates = [(pub, value) for c, m, pub, arrival, value in rows
                  if c == country and m == month and pub <= publication and arrival <= knowledge]
    return max(candidates)[1] if candidates else None


def run(inputs, oracle, manifest, output):
    source = read(manifest)
    assert digest(inputs) == source["inputs_sha256"] and digest(oracle) == source["oracle_sha256"]
    cases, labels = read(inputs), read(oracle)
    assert len(cases) == len(labels) == source["pairs"]
    counts = Counter()
    for case, target in zip(cases, labels, strict=True):
        assert case["id"] == target["id"]
        country = case["country"]
        year, month = map(int, case["observation"].split("-"))
        observation = year*12 + month-1
        cutoff = case["publication_and_knowledge_cutoff"]
        expected = target["answers"]
        assert expected["before"] == expected["sham"] and expected["before"] != expected["after"]
        for view in VIEWS:
            rows = materialize(case, view)
            assert scan(rows, country, observation, cutoff, cutoff) == expected[view]
            counts["registered_oracle_views"] += 1
            orders = (rows, list(reversed(rows)), sorted(rows, key=lambda row: (row[3], row[2])))
            publication_clock = (cutoff-1, cutoff, cutoff+1)
            arrival_clock = (cutoff-1, cutoff, cutoff+1)
            for build, (name, ordered) in product(BUILDERS, zip(ORDERS, orders, strict=True)):
                indexes = {}
                for c, m, pub, arrival, value in ordered:
                    key = (c, m)
                    if key not in indexes:
                        indexes[key] = build(None)
                    indexes[key].insert(pub, arrival, value)
                index = indexes[country, observation]
                for publication, knowledge in product(publication_clock, arrival_clock):
                    observed = index.lookup(publication, knowledge)
                    assert observed == scan(rows, country, observation, publication, knowledge), (case["id"], view, name)
                    counts[f"{build.__name__}_scan_agreement"] += 1
                assert build(None).lookup(cutoff, cutoff) is None
                counts["reset_abstentions"] += 1
    write_json(output, {"protocol": "kam-ld12-natural-revision-visibility-v1", "pairs": len(cases),
                        "views": VIEWS, "orders": ORDERS, "counts": dict(counts),
                        "script_sha256": digest(Path(__file__)), "manifest_sha256": digest(manifest),
                        "input_sha256": digest(inputs), "oracle_sha256": digest(oracle)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "oracle", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.inputs, args.oracle, args.manifest, args.output)

#!/usr/bin/env python3
"""Compare an exact blocked two-clock index with the tree and sorted array."""

import argparse
from bisect import bisect_left, bisect_right
import json
from pathlib import Path
from sys import getsizeof

from audit_kam_natural_data import digest
from benchmark_kam_dynamic_revision_index import DEPTHS, OnlineHistory, SEEDS, subset_mix
from benchmark_kam_live_revision_index import (ActiveSortedHistory, ScheduledHistoryTree, arrivals, event_hash, oracle,
                                              requests, run_one)
from kam_math_kl_protocol import write_json
from prepare_kam_eurostat_vintages import INDICATORS, records

PROTOCOL = "kam-blocked-revision-index-v1"
BLOCK = 64


class BlockedHistory:
    __slots__ = ("block_size", "maxima", "minima", "blocks")

    def __init__(self, _calendar=None, block_size=BLOCK):
        assert block_size > 0
        self.block_size = block_size
        self.maxima, self.minima, self.blocks = [], [], []

    def insert(self, published, received, payload):
        event = (published, received, payload)
        if not self.blocks:
            self.maxima.append(published)
            self.minima.append(received)
            self.blocks.append([event])
            return
        slot = min(bisect_left(self.maxima, published), len(self.maxima) - 1)
        rows = self.blocks[slot]
        here = bisect_left(rows, (published,))
        if here < len(rows) and rows[here][0] == published:
            raise ValueError(f"Duplicate publication slot {published}")
        rows.insert(here, event)
        if len(rows) <= 2*self.block_size:
            self.maxima[slot] = rows[-1][0]
            self.minima[slot] = min(self.minima[slot], received)
        else:
            left, right = rows[:self.block_size], rows[self.block_size:]
            self.blocks[slot:slot+1] = [left, right]
            self.maxima[slot:slot+1] = [left[-1][0], right[-1][0]]
            self.minima[slot:slot+1] = [min(r[1] for r in left), min(r[1] for r in right)]

    def lookup(self, publication, known):
        if not self.blocks:
            return None
        first = min(bisect_left(self.maxima, publication), len(self.maxima) - 1)
        for index in range(first, -1, -1):
            if self.minima[index] > known:
                continue
            history = self.blocks[index]
            stop = bisect_right(history, (publication, float("inf"))) if index == first else len(history)
            for offset in range(stop-1, -1, -1):
                _, received, payload = history[offset]
                if received <= known:
                    return payload
        return None


def audit_index(histories):
    blocks = 0
    size = 0
    for history in histories.values():
        structure = BlockedHistory()
        for item in sorted(history, key=lambda x: (x[1], x[0])):
            structure.insert(*item)
        grouped = structure.blocks
        assert [item for group in grouped for item in group] == history
        assert all(0 < len(r) <= 2*BLOCK for r in grouped)
        assert [x[-1][0] for x in grouped] == structure.maxima
        assert [min(y[1] for y in x) for x in grouped] == structure.minima
        blocks += len(grouped)
        size += getsizeof(structure) + sum(getsizeof(x) for x in (structure.maxima, structure.minima, grouped))
        size += sum(getsizeof(x) + sum(getsizeof(y) for y in x) for x in grouped)
    return {"total_blocks": blocks, "container_bytes": size}


def run(fed, euro, seed, n):
    american = json.loads(fed.read_bytes())
    _, geos, dims, fixed = INDICATORS["unemployment"]
    label, raw = records(euro, geos, dims, fixed)
    european = {"rows": [{"series": c, "observation": i, "vintage": d} for c, i, d, _ in raw]}
    builders = {"blocked-64": BlockedHistory, "online-tree": OnlineHistory,
                "scheduled-tree": ScheduledHistoryTree, "bisect-and-scan": ActiveSortedHistory}
    indexes = list(builders)
    results = {}
    cohorts = (("fed", american, None), ("eurostat", european, None), *((str(depth), None, depth) for depth in DEPTHS))
    for index, (name, data, depth) in enumerate(cohorts):
        events, banks = arrivals(data, depth, seed)
        calendars = {group: [r[0] for r in bank] for group, bank in banks.items()}
        empty = dict.fromkeys(banks)
        mixed = requests(banks, seed + 14837 + 1000*index, n)
        heavy = subset_mix(mixed, seed+427+index)
        output = {}
        for profile, query in (("mixed", mixed), ("fresh-heavy", heavy)):
            truth = oracle(banks, query)
            measured = {name_: [] for name_ in builders}
            for repeat in range(len(indexes)):
                offset = (seed + repeat) % len(indexes)
                for method in indexes[offset:] + indexes[:offset]:
                    plan = calendars if method == "scheduled-tree" else empty
                    measured[method].append(run_one(builders[method], events, plan, query, truth))
            output[profile] = {"queries": n, "query_sha256": event_hash(query), "oracle_sha256": event_hash(truth),
                               "results": measured}
        results[name] = {"publication_rows": len(events), "addresses": len(banks),
                         "event_sha256": event_hash(events), "profiles": output, "blocked_index": audit_index(banks)}
    return {"protocol": PROTOCOL, "seed": seed, "source_sha256": digest(Path(__file__)), "block_size": BLOCK,
            "input_sha256": {"fed": digest(fed), "eurostat": digest(euro)}, "eurostat_snapshot": label, "panels": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fed", "euro", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--queries", type=int, default=20_000)
    args = p.parse_args()
    write_json(args.output, run(args.fed, args.euro, args.seed, args.queries))

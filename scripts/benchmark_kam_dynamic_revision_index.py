#!/usr/bin/env python3
"""Audit online two-clock indexing without a predeclared publication calendar."""

import argparse
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from sys import getsizeof

from audit_kam_natural_data import digest
from benchmark_kam_live_revision_index import (ActiveSortedHistory, ScheduledHistoryTree, arrivals, event_hash, oracle,
                                              requests, run_one)
from kam_math_kl_protocol import write_json
from prepare_kam_eurostat_vintages import INDICATORS, records

PROTOCOL = "kam-dynamic-revision-index-v1"
SEEDS = (741885, 230619, 795173, 923918)
DEPTHS = (32, 2048, 8192)
MASK = (1 << 64) - 1


class Revision:
    __slots__ = ("published", "received", "payload", "priority", "minimum", "left", "right")

    def __init__(self, published, received, payload, priority):
        self.published = published
        self.received = received
        self.payload = payload
        self.priority = priority
        self.minimum = received
        self.left = self.right = None

    def refresh(self):
        earliest = self.received
        if self.left is not None:
            earliest = min(earliest, self.left.minimum)
        if self.right is not None:
            earliest = min(earliest, self.right.minimum)
        self.minimum = earliest


def priority(publication):
    value = (publication + 0x9E3779B97F4A7C15) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


def insert(node, row):
    if node is None:
        return row
    if row.published < node.published:
        root = insert(node.left, row)
        node.left = root
        if root.priority < node.priority:
            node.left, root.right = root.right, node
            node.refresh()
            node = root
    elif row.published > node.published:
        root = insert(node.right, row)
        node.right = root
        if root.priority < node.priority:
            node.right, root.left = root.left, node
            node.refresh()
            node = root
    else:
        raise ValueError(f"Duplicate publication slot {row.published}")
    node.refresh()
    return node


def newest(node, publication, received):
    if node is None or node.minimum > received:
        return None
    if node.published > publication:
        return newest(node.left, publication, received)
    best = newest(node.right, publication, received)
    if best is not None:
        return best
    if node.received <= received:
        return node.payload
    return newest(node.left, publication, received)


class OnlineHistory:
    def __init__(self, _calendar):
        self.root = None

    def insert(self, published, received, payload):
        self.root = insert(self.root, Revision(published, received, payload, priority(published)))

    def lookup(self, published, received):
        return newest(self.root, published, received)


def footprint(rows, builders):
    structures = {}
    for name, build in builders.items():
        size, heights = 0, []
        for history in rows.values():
            node = build([r[0] for r in history] if name == "scheduled-tree" else None)
            for item in sorted(history, key=lambda v: (v[1], v[0])):
                node.insert(*item)
            size += getsizeof(node)
            if name == "online-tree":
                stack = [(node.root, 1)]
                height = 0
                while stack:
                    current, depth = stack.pop()
                    height = max(height, depth)
                    size += getsizeof(current)
                    arrivals = [current.received]
                    for child in (current.left, current.right):
                        if child is not None:
                            assert current.priority <= child.priority
                            arrivals.append(child.minimum)
                            stack.append((child, depth + 1))
                    assert current.minimum == min(arrivals)
                heights.append(height)
            elif name == "scheduled-tree":
                size += sum(getsizeof(a) for a in (node.vintages, node.payloads, node.minimum))
                heights.append(node.size.bit_length())
            else:
                size += getsizeof(node.rows) + sum(getsizeof(r) for r in node.rows)
        structures[name] = {"index_container_bytes": size, "max_height": max(heights, default=None),
                            "median_height": median(heights) if heights else None}
    return structures


def subset_mix(jobs, seed):
    rng = Random(seed)
    output = []
    for served, index, profile, group, pub, known in jobs:
        if profile == "retrospective" and rng.random() >= .02:
            profile, known = "fresh", served
        output.append((served, index, profile, group, pub, known))
    return output


def run(fed, euro, seed, n_queries):
    fed_data = json.loads(fed.read_bytes())
    _, geos, dims, fixed = INDICATORS["unemployment"]
    label, raw_data = records(euro, geos, dims, fixed)
    european = {"rows": [{"series": c, "observation": i, "vintage": d} for c, i, d, _ in raw_data]}
    builders = {"online-tree": OnlineHistory, "scheduled-tree": ScheduledHistoryTree, "bisect-and-scan": ActiveSortedHistory}
    panels = {}
    for index, (name, data, depth) in enumerate((("fed", fed_data, None), ("eurostat", european, None),
                                               *((str(d), None, d) for d in DEPTHS))):
        events, banks = arrivals(data, depth, seed)
        schedules = {group: [r[0] for r in bank] for group, bank in banks.items()}
        jobs = requests(banks, seed + 14837 + 1000 * index, n_queries)
        modes = {}
        for label_, query in (("mixed", jobs), ("fresh-heavy", subset_mix(jobs, seed + 427 + index))):
            truth = oracle(banks, query)
            measurements = {method: [] for method in builders}
            for repeat in range(3):
                order = list(builders)
                rotation = (seed + repeat) % len(order)
                for method in order[rotation:] + order[:rotation]:
                    # The online methods receive no publication coordinates in advance.
                    plan = schedules if method == "scheduled-tree" else dict.fromkeys(schedules)
                    measurements[method].append(run_one(builders[method], events, plan, query, truth))
            modes[label_] = {"requests": len(query), "retrospective": sum(r[2] == "retrospective" for r in query),
                             "requests_sha256": event_hash(query), "labels_sha256": event_hash(truth), "results": measurements}
        panels[name] = {"events_sha256": event_hash(events), "publication_rows": len(events), "addresses": len(banks),
                        "max_calendar_length": max(map(len, banks.values())), "modes": modes, "structures": footprint(banks, builders)}
    return {"protocol": PROTOCOL, "seed": seed, "platform": platform.platform(), "eurostat_snapshot": label,
            "source_sha256": digest(Path(__file__)), "fed_catalog_sha256": digest(fed), "eurostat_data_sha256": digest(euro),
            "panels": panels}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for argument in ("fed", "euro", "output"):
        p.add_argument(argument, type=Path)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    p.add_argument("--queries", type=int, default=20_000)
    args = p.parse_args()
    write_json(args.output, run(args.fed, args.euro, args.seed, args.queries))

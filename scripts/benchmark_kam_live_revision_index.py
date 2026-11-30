#!/usr/bin/env python3
"""Compare online point updates and retrospective lookup on exactly labeled revision streams."""

import argparse
from bisect import bisect_left, bisect_right, insort
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from run_kam_vintage_stream import HistoryTree

PROTOCOL = "kam-live-revision-index-v1"
DEPTHS = (32, 256, 2048, 8192)
PROFILES = ("fresh", "retrospective")
ALGORITHMS = ("scheduled-tree", "bisect-and-scan")
SEEDS = (741885, 230619, 795173, 923918)


class ScheduledHistoryTree(HistoryTree):
    """Use a fixed publication calendar and install records only after their arrival."""

    def __init__(self, schedule):
        super().__init__((vintage, float("inf"), None) for vintage in schedule)

    def insert(self, vintage, arrived, payload):
        slot = bisect_left(self.vintages, vintage)
        if slot == len(self.vintages) or self.vintages[slot] != vintage:
            raise ValueError(f"Unknown publication slot {vintage}")
        node = self.size + slot
        if self.payloads[slot] is not None:
            raise ValueError(f"Publication slot {vintage} already has a record")
        self.payloads[slot] = payload
        self.minimum[node] = arrived
        while node > 1:
            node //= 2
            updated = min(self.minimum[2 * node], self.minimum[2 * node + 1])
            if updated == self.minimum[node]:
                break
            self.minimum[node] = updated


class ActiveSortedHistory:
    """Maintain only arrived records and search backward inside the publication prefix."""

    def __init__(self, _schedule):
        self.rows = []

    def insert(self, vintage, arrived, payload):
        insort(self.rows, (vintage, arrived, payload))

    def lookup(self, vintage, known):
        stop = bisect_right(self.rows, (vintage, float("inf")))
        for at in range(stop - 1, -1, -1):
            _, arrived, payload = self.rows[at]
            if arrived <= known:
                return payload
        return None


def event_hash(events):
    return sha256(json.dumps(events, separators=(",", ":")).encode()).hexdigest()


def arrivals(catalog, depth, seed):
    rng = Random(seed)
    if depth is None:
        groups = {}
        base = [(groups.setdefault((row["series"], row["observation"]), len(groups)), row["vintage"])
                for row in catalog["rows"]]
    else:
        base = [(group, vintage) for group in range(16) for vintage in range(depth)]
    events, banks = [], defaultdict(list)
    for payload, (group, vintage) in enumerate(base):
        delay = rng.randrange(2500, 12500) if rng.random() < .04 else rng.randrange(0, 550)
        entry = (vintage, vintage * 1000 + delay, payload)
        events.append((group, *entry))
        banks[group].append(entry)
    for history in banks.values():
        history.sort()
        assert len({r[0] for r in history}) == len(history)
    return sorted(events, key=lambda event: (event[2], event[0], event[1])), banks


def requests(banks, seed, count):
    rng = Random(seed)
    groups = sorted(banks)
    jobs = []
    for index in range(count):
        group = rng.choice(groups)
        bank = banks[group]
        current = rng.randrange(len(bank))
        vintage, arrived, _ = bank[current]
        serve_time = arrived + rng.randrange(1500)
        if index % 2:
            historical = rng.randrange(current + 1)
            as_known = min(serve_time, bank[historical][1] + rng.randrange(-500, 501))
            profile = "retrospective"
        else:
            as_known = serve_time
            profile = "fresh"
        jobs.append((serve_time, index, profile, group, vintage + rng.randrange(-2, 3), as_known))
    return sorted(jobs)


def oracle(banks, jobs):
    # This loop does no maintenance and sees every archived event. It can use the
    # knowledge cutoff directly because the request's serve time is at least as late.
    labels = [None] * len(jobs)
    for served, index, _, group, publication, known in jobs:
        assert known <= served
        bank = banks[group]
        stop = bisect_right(bank, (publication, float("inf")))
        for vintage, arrived, payload in reversed(bank[:stop]):
            if vintage <= publication and arrived <= known:
                labels[index] = payload
                break
    return labels


def percentiles(samples):
    assert samples
    rank = sorted(samples)
    return {"median_ns": median(rank), "p95_ns": rank[(95 * len(rank) + 99) // 100 - 1],
            "p99_ns": rank[(99 * len(rank) + 99) // 100 - 1]}


def run_one(build, events, schedules, jobs, truth):
    started = perf_counter_ns()
    online = {group: build(schedule) for group, schedule in schedules.items()}
    setup = perf_counter_ns() - started
    reads = defaultdict(list)
    writes, outputs = [], [None] * len(jobs)
    at = 0
    started = perf_counter_ns()
    for served, index, profile, group, publication, known in jobs:
        while at < len(events) and events[at][2] <= served:
            address, vintage, arrived, payload = events[at]
            before = perf_counter_ns()
            online[address].insert(vintage, arrived, payload)
            writes.append(perf_counter_ns() - before)
            at += 1
        before = perf_counter_ns()
        outputs[index] = online[group].lookup(publication, known)
        reads[profile].append(perf_counter_ns() - before)
    total = perf_counter_ns() - started
    assert outputs == truth
    return {"build_ns": setup, "maintenance_and_read_ns": total, "records_inserted": at,
            "write": percentiles(writes), "read": {key: percentiles(times) for key, times in reads.items()}}


def run(catalog_path, seed, query_count):
    from collections import Counter

    catalog = json.loads(catalog_path.read_text())
    panels = {}
    for depth in (None, *DEPTHS):
        events, banks = arrivals(catalog, depth, seed)
        schedules = {group: [r[0] for r in bank] for group, bank in banks.items()}
        jobs = requests(banks, seed + 14837, query_count)
        truth = oracle(banks, jobs)
        missing = Counter(profile for _, index, profile, *_ in jobs if truth[index] is None)
        builds = dict(zip(ALGORITHMS, (ScheduledHistoryTree, ActiveSortedHistory), strict=True))
        order = ALGORITHMS if seed % 2 else ALGORITHMS[::-1]
        times = {name: [] for name in ALGORITHMS}
        for turn in range(3):
            for name in (order if turn % 2 == 0 else order[::-1]):
                times[name].append(run_one(builds[name], events, schedules, jobs, truth))
        panels["vintage-archive" if depth is None else str(depth)] = {
            "records": len(events), "histories": len(banks), "requests": len(jobs),
            "missing_by_profile": dict(missing), "event_sha256": event_hash(events),
            "query_sha256": event_hash(jobs), "label_sha256": event_hash(truth), "methods": times}
    return {"protocol": PROTOCOL, "seed": seed, "platform": platform.platform(),
            "catalog_sha256": digest(catalog_path), "source_sha256": digest(Path(__file__)), "panels": panels}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--queries", type=int, default=20_000)
    options = p.parse_args()
    if options.queries < 2:
        p.error("--queries must be at least 2")
    write_json(options.output, run(options.catalog, options.seed, options.queries))

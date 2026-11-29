#!/usr/bin/env python3
"""Summarize the campaign at its deadline using worker states and allocation samples."""

import argparse
import ast
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

from kam_math_kl_protocol import write_json


ACTIVE = re.compile(r" active (\[.*?\]) failed ")
SNAPSHOT = re.compile(r"^(\S+) \S+ allocated (\{[^\n]*?\}) campaign (\[[^\n]*?\])$")


def read(path):
    return json.loads(path.read_bytes())


def visible_states(scope, deadline, last_active):
    tasks = read(scope / "tasks.json")
    task_names = {row["name"] for row in tasks}
    assert len(task_names) == len(tasks)
    cutoff = deadline.timestamp()
    observed = {}
    superseded = 0
    for path in (scope / "state").glob("*.json"):
        receipt = read(path)
        name = receipt["task"]
        assert path.stem == name
        if receipt["state"] == "superseded":
            superseded += receipt["changed_at"] <= cutoff
        elif name in task_names:
            observed[name] = receipt

    statuses = {}
    completed = []
    for name in sorted(task_names):
        row = observed.get(name)
        if row is None or row.get("started", float("inf")) > cutoff:
            statuses[name] = "active_in_last_snapshot" if name in last_active else "unclaimed"
        elif row.get("ended", float("inf")) > cutoff:
            statuses[name] = "running_at_cutoff"
        else:
            statuses[name] = row["state"]
        if statuses[name] == "completed":
            assert row["ended"] >= row["started"] and row["exit"] == 0
            completed.append({
                "task": name,
                "job": str(row["job"]),
                "started": datetime.fromtimestamp(row["started"], deadline.tzinfo).isoformat(timespec="milliseconds"),
                "ended": datetime.fromtimestamp(row["ended"], deadline.tzinfo).isoformat(timespec="milliseconds"),
                "wall_seconds": round(row["ended"] - row["started"], 3),
            })
    return statuses, completed, superseded


def allocation_snapshots(log, deadline):
    rows = []
    active = []
    in_scope = False
    for line in log.splitlines():
        match = SNAPSHOT.fullmatch(line)
        if match is None:
            status = ACTIVE.search(line)
            if in_scope and status:
                active = ast.literal_eval(status[1])
            continue
        when = datetime.fromisoformat(match[1])
        in_scope = when <= deadline
        if not in_scope:
            continue
        allocation = ast.literal_eval(match[2])
        campaign = ast.literal_eval(match[3])
        shared_bala = int(allocation.get("bala1s", 0))
        accounts = Counter(job[1] for job in campaign)
        assert accounts["bala1s"] <= shared_bala
        rows.append((when, len(campaign), shared_bala, accounts))

    assert rows and rows == sorted(rows, key=lambda row: row[0])
    peak = max(rows, key=lambda row: row[1])
    last = rows[-1]
    exceedances = [
        {"time": when.isoformat(), "shared_bala_allocated": bala, "campaign_bala_allocated": accounts["bala1s"]}
        for when, _, bala, accounts in rows if bala > 2
    ]
    return {
        "count": len(rows),
        "max_campaign_gpu_workers": peak[1],
        "peak_sample_time": peak[0].isoformat(),
        "peak_campaign_by_account": dict(peak[3]),
        "last_sample_time": last[0].isoformat(),
        "last_campaign_gpu_workers": last[1],
        "last_shared_bala_allocated": last[2],
        "shared_bala_samples_over_two": exceedances,
        "last_active_tasks": active,
        "timeline": [
            {"time": when.isoformat(), "campaign_bala": accounts["bala1s"], "campaign_uf_dsi": accounts["uf-dsi"],
             "campaign_uf_sps": accounts["uf-sps"], "total_campaign": count}
            for when, count, _, accounts in rows
        ],
    }


def recovered_attempts(scope, deadline):
    receipts = []
    for path in sorted((scope / "failed-attempts").glob("*.json")):
        row = read(path)
        assert row["state"] == "failed" and row["started"] <= row["ended"]
        if row["ended"] > deadline.timestamp():
            continue
        end = datetime.fromtimestamp(row["ended"], deadline.tzinfo)
        receipts.append({
            "task": row["task"],
            "job": str(row["job"]),
            "exit": row["exit"],
            "ended": end.isoformat(timespec="milliseconds"),
            "wall_seconds": round(row["ended"] - row["started"], 3),
        })
    return receipts


def summarize(scope, log, deadline):
    contents = log.read_bytes()
    snapshots = allocation_snapshots(contents.decode(), deadline)
    statuses, receipts, superseded = visible_states(scope, deadline, snapshots["last_active_tasks"])
    return {
        "deadline": deadline.isoformat(),
        "registered": len(statuses),
        "counts": dict(Counter(statuses.values())),
        "superseded_parent_tasks": superseded,
        "timed_completed_gpu_task_hours": sum(row["wall_seconds"] for row in receipts) / 3600,
        "distinct_slurm_jobs_with_completed_tasks": len({row["job"] for row in receipts}),
        "last_completed_task_time": max((row["ended"] for row in receipts), default=None),
        "allocation_samples": snapshots,
        "snapshot_sha256": sha256(contents).hexdigest(),
        "completed_gpu_task_receipts": receipts,
        "archived_failed_attempts": recovered_attempts(scope, deadline),
        "unfinished_by_state": {key: [name for name, state in statuses.items() if state == key]
                                for key in sorted(set(statuses.values()) - {"completed"})},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("watch_log", type=Path)
    parser.add_argument("deadline", type=datetime.fromisoformat)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.collected, args.watch_log, args.deadline))

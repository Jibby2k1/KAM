#!/usr/bin/env python3
"""Measure warm prefix reuse for a decision-only A/B interface."""

from argparse import ArgumentParser
import importlib.util
import json
import os
from pathlib import Path
from statistics import median

import numpy as np


BASE = Path(__file__).resolve().parent
PARENT = BASE.parent / "native_prefix_localize"
spec = importlib.util.spec_from_file_location("frozen_prefix_localize", PARENT / "localize.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
ancestor = previous.ancestor
read, dump, require, digest = previous.read, previous.dump, previous.require, previous.digest
ARMS = ancestor.ARMS


def checked_source():
    plan = read(BASE / "protocol.json")
    lock = BASE / "execution-lock.json"
    require(read(BASE / "design-lock.json")["protocol_sha256"] == digest(BASE / "protocol.json"),
            "the prospective protocol changed")
    for name, expected in read(lock)["files"].items():
        require(digest(BASE / name) == expected, "the timing source changed")
    for name, expected in plan["dependencies"].items():
        require(digest(PARENT / name) == expected, "the localization source changed")
    _, original, model_plan, _ = previous.verified()
    parent = read(PARENT / "aggregate.json")
    require(parent["eligible_for_separate_choice_only_timing_protocol"] and parent["natural_inputs_read"] == 0,
            "the localization outcome did not admit this independent scope")
    new_shapes = {(item["batch"], item["shared_tokens"], item["total_tokens"]) for item in plan["cells"]}
    old_shapes = {(item["batch"], item["shared_tokens"], item["total_tokens"]) for item in original["cells"]}
    require(len(new_shapes) == len(plan["cells"]) == 6 and new_shapes.isdisjoint(old_shapes)
            and plan["input_recipe"]["shared_text"] != original["input_recipe"]["shared_text"]
            and plan["input_recipe"]["suffix_text"] != original["input_recipe"]["suffix_text"],
            "the timing panel is not separate")
    return plan, model_plan, digest(lock)


def choices_exact(checks):
    return all(x["choice_or_tie_changes"] == 0 for x in checks)


def summarize(logs, paired, cfg):
    full, shared = (logs[arm] for arm in ARMS)
    require(len(full) == len(shared) == len(paired) == cfg["paired_blocks"]
            and all(x["seconds"] > 0 and x["active_peak_increment_bytes"] > 0 for x in full + shared),
            "incomplete or unmeasurable timing block")
    elapsed = [s["seconds"] / f["seconds"] for f, s in zip(full, shared, strict=True)]
    memory = [s["active_peak_increment_bytes"] / f["active_peak_increment_bytes"]
              for f, s in zip(full, shared, strict=True)]
    choices = choices_exact(paired + [r["against_same_arm_warm"] for r in full + shared])
    n_speed = sum(ratio <= cfg["time_ratio_ceiling"] for ratio in elapsed)
    speed = median(elapsed) <= cfg["time_ratio_ceiling"] and n_speed >= cfg["minimum_blocks_with_required_saving"]
    peak = median(memory) <= cfg["memory_ratio_ceiling"]
    return {
        "paired_elapsed_ratios": elapsed, "paired_incremental_peak_ratios": memory,
        "median_elapsed_ratio": median(elapsed), "median_incremental_peak_ratio": median(memory),
        "elapsed_blocks_meeting_saving": n_speed, "timed_decision_gate": choices,
        "time_gate": speed, "memory_gate": peak, "practical_cell_gate": choices and speed and peak,
    }


def run(out, model, plan, model_plan, lock):
    sweep = ancestor.SweepReader(model, model_plan)
    cache_checks = ancestor.raw_fixture(sweep)
    cache_pass = all(x["position_and_active_capacity_exact"] and x["raw_changes_to_repeated"] == 0
                     and x["raw_changes_to_pinned_oneshot_when_batch4"] in (0, None) for x in cache_checks)
    jobs = ancestor.model_inputs(sweep, plan)
    warm = []
    references = []
    for _, inputs in jobs:
        first, second = ({arm: sweep.score(inputs, arm) for arm in ARMS} for _ in range(2))
        warm.append({
            "paired": [previous.compare(pair[ARMS[0]], pair[ARMS[1]]) for pair in (first, second)],
            "within_arm": {arm: previous.compare(first[arm], second[arm]) for arm in ARMS},
        })
        references.append(first)
    warm_pass = all(choices_exact(row["paired"] + list(row["within_arm"].values())) for row in warm)
    report = {
        "execution_lock_sha256": lock, "natural_inputs_read": 0, "runtime": sweep.reader.runtime,
        "raw_cache_boundary": cache_checks, "raw_cache_gate": cache_pass, "warm_decision_gate": warm_pass,
        "warm_comparisons": [shape | metrics for (shape, _), metrics in zip(jobs, warm, strict=True)],
        "timed_cells": 0,
    }
    if not cache_pass or not warm_pass:
        dump(out, report)
        print("Predeclared generated decision or cache gate stopped timing.")
        return
    cfg = plan["timing"]
    rng = np.random.default_rng(cfg["order_seed"])
    traces = [{arm: [] for arm in ARMS} for _ in jobs]
    pairs = [[] for _ in jobs]
    order = []
    for _ in range(cfg["paired_blocks"]):
        block = []
        for i in rng.permutation(len(jobs)):
            arm_order = [str(x) for x in rng.permutation(ARMS)]
            block.append({"cell": int(i), "arms": arm_order})
            observed = {}
            for arm in arm_order:
                output, costs = sweep.timed(jobs[i][1], arm)
                observed[arm] = output
                traces[i][arm].append(costs | {"against_same_arm_warm": previous.compare(references[i][arm], output)})
            pairs[i].append(previous.compare(observed[ARMS[0]], observed[ARMS[1]]))
        order.append(block)
    rows = [shape | summarize(trace, paired, cfg) | {"paired_output": paired, "timing_by_arm": trace}
            for (shape, _), trace, paired in zip(jobs, traces, pairs, strict=True)]
    high_overlap = [row for row in rows if row["shared_tokens"] * 4 == row["total_tokens"] * 3]
    report.update({
        "timed_cells": len(rows), "cells": rows, "timing_order": order,
        "all_timed_choices_and_ties_exact": all(row["timed_decision_gate"] for row in rows),
        "all_practical_cells": all(row["practical_cell_gate"] for row in rows),
        "all_high_overlap_practical_cells": all(row["practical_cell_gate"] for row in high_overlap),
    })
    dump(out, report)
    print(json.dumps({
        "timed_cells": report["timed_cells"],
        "practical_cells": sum(row["practical_cell_gate"] for row in rows),
        "all_timed_choices_and_ties_exact": report["all_timed_choices_and_ties_exact"],
    }, sort_keys=True))


def static_fixture(plan):
    panel = ancestor.token_panel(plan, list(range(52)), [4, 8], [51, 52, 53], list(range(71, 79)))
    require(len(panel) == 6, "synthetic token geometry fixture changed")
    a = np.array([[4.0, 1.0], [2.0, 2.0]], dtype=np.float32)
    b = np.array([[4.25, 1.0], [2.5, 2.5]], dtype=np.float32)
    diff = previous.compare(a, b)
    require(diff["AB_bits_equal"] == 1 and choices_exact([diff]), "stable choices can have changed bits")
    bad = previous.compare(a, np.array([[4.0, 1.0], [2.0, 0.0]], dtype=np.float32))
    require(bad["tie_status_changes"] == 1 and not choices_exact([bad]), "tie status change must fail")
    cfg = plan["timing"]
    base = {"seconds": 10, "active_peak_increment_bytes": 100, "against_same_arm_warm": diff}
    shared = base | {"seconds": 8, "active_peak_increment_bytes": 110}
    n = cfg["paired_blocks"]
    require(summarize({ARMS[0]: [base] * n, ARMS[1]: [shared] * n}, [diff] * n, cfg)["practical_cell_gate"]
            and not summarize({ARMS[0]: [base] * n, ARMS[1]: [shared] * n}, [diff] * (n-1) + [bad], cfg)["practical_cell_gate"],
            "fixed gate fixture changed")
    print("Locked six-cell token geometry, paired timing gate, and numerical choice/tie fixtures passed.")


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--static-check", action="store_true")
    opts = cli.parse_args()
    plan, model_plan, lock = checked_source()
    if opts.static_check:
        static_fixture(plan)
        return
    require(opts.model and opts.output and not opts.output.exists(), "supply pinned model and fresh receipt path")
    run(opts.output, opts.model, plan, model_plan, lock)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Freeze and summarize a LongBench v2 transfer of the unchanged cache benchmark."""

import argparse
from collections import Counter
from math import expm1, log
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import beta

from audit_kam_natural_data import digest, stable
from benchmark_kam_quality_cache_agreement import (
    ARMS, PROTOCOL as LEGACY, REPEATS, SHARDS, SOURCE, aligned, top,
)
from eval_kam_longbench_v2_matched import CAP, ORDERS, PROTOCOL as PARENT
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read
from prepare_kam_quality_four_branch import common_prefix

PROTOCOL = "kam-longbench-v2-cache-parity-v1"
DEVICE = "rtx6000"
PILOT_N = 8
MAX_SUFFIX = 384


def freeze(work, parent, policy):
    parent_lock = parent / "longbench-v2-manifest.json"
    material = parent / "longbench-v2-material.json"
    spec = read(parent_lock)
    assert spec["protocol"] == PARENT and spec["cap"] == CAP and spec["orders"] == list(map(list, ORDERS))
    assert spec["inputs_sha256"] == digest(material)
    policy_data = read(policy)
    assert policy_data["protocol"] == LEGACY and policy_data["guard_radius"][DEVICE] == .28125
    body = read(material)
    eligible, excluded = {}, Counter()
    for case, row in sorted(zip(spec["records"], body["cases"], strict=True),
                            key=lambda e: stable(PROTOCOL + e[0]["id"])):
        ident = case["id"]
        assert row["id"] == ident and keyed(row) == case["digest"]
        if case["distinct_options"] != 4:
            excluded["repeated-option-text"] += 1
            continue
        prefix = [*body["prefix"], *row["source_tokens"]]
        lengths = {len(t) for t in row["tails"]}
        if len(lengths) != 1 or len(prefix) + next(iter(lengths)) != CAP:
            excluded["unequal-or-nonfull-width"] += 1
            continue
        shared = common_prefix(row["tails"])
        suffixes = [tail[shared:] for tail in row["tails"]]
        if len(suffixes[0]) > MAX_SUFFIX:
            excluded["long-divergent-suffix"] += 1
            continue
        source = case["source_sha256"]
        if source in eligible:
            excluded["already-represented-source"] += 1
            continue
        full = [prefix + t for t in row["tails"]]
        actual_prefix = prefix + row["tails"][0][:shared]
        assert len({tuple(s) for s in suffixes}) == 4
        assert all(actual_prefix + s == f for s, f in zip(suffixes, full, strict=True))
        eligible[source] = ({"id": ident, "prefix": actual_prefix, "suffixes": suffixes},
                            {"id": ident, "source_sha256": source, "domain": case["domain"], "gold": case["label"],
                             "width": CAP, "different_tokens": len(suffixes[0]), "digest": keyed(full)})
    assert len(eligible) + sum(excluded.values()) == len(body["cases"])
    selected = sorted(eligible.values(), key=lambda pair: (-pair[1]["different_tokens"], pair[1]["id"]))[:PILOT_N]
    pilot_ids = {r["id"] for r, _ in selected}
    test = [pair for pair in eligible.values() if pair[0]["id"] not in pilot_ids]
    assert len(test) >= 299 and len(selected) == PILOT_N
    raw, records = map(list, zip(*test, strict=True))
    inputs = work / "cache-check-inputs.json"
    pilot_inputs = work / "cache-check-pilot-inputs.json"
    write_json(inputs, raw)
    write_json(pilot_inputs, [r for r, _ in selected])
    write_json(work / "cache-check-manifest.json",
               {"protocol": LEGACY, "study_protocol": PROTOCOL, "source_sha256": digest(Path(__file__)),
                "parent_sha256": digest(parent_lock), "policy_source_sha256": digest(policy),
                "tokenizer_sha256": spec["tokenizer_sha256"], "input_sha256": digest(inputs),
                "pilot_sha256": digest(pilot_inputs), "pilot_count": len(selected),
                "guard_radius": {DEVICE: .28125}, "cases": records, "pilot_cases": [r for _, r in selected],
                "exclusions": dict(excluded)})


def upper_limit(bad, total):
    if total == 0 or bad == total:
        return 1.
    if bad == 0:
        return -expm1(log(.05)/total)
    return float(beta.ppf(.95, bad+1, total-bad))


def summary(work, output):
    manifest = work / "cache-check-manifest.json"
    spec = read(manifest)
    assert spec["study_protocol"] == PROTOCOL and spec["source_sha256"] == digest(Path(__file__))
    pilot = work / f"cache-check-pilot-{DEVICE}.json"
    ready = read(pilot)
    assert ready["gate"] and ready["identity"]["source_sha256"] == digest(SOURCE)
    assert ready["identity"]["manifest_sha256"] == digest(manifest)
    signed = {p.stem: digest(p) for p in (manifest, pilot)}
    files = []
    for index in range(SHARDS):
        path = work / f"cache-check-{DEVICE}-{index}.json"
        packet = read(path)
        assert packet["identity"] == ready["identity"] and packet["shard"] == index
        assert packet["pilot_sha256"] == digest(pilot)
        assert [q["id"] for q in packet["rows"]] == [r["id"] for r in spec["cases"][index::SHARDS]]
        files.extend(packet["rows"])
        signed[path.stem] = digest(path)
    total = len(files)
    assert total == len({r["source_sha256"] for r in spec["cases"]}) and total == len(spec["cases"])
    for question in files:
        assert all(len(question["arms"][arm]) == REPEATS for arm in ARMS)
    truth = [[top(aligned(r["result"])) for r in question["arms"]["flash"]] for question in files]
    report = {}
    for arm in ARMS:
        questions = [question["arms"][arm] for question in files]
        mismatches = [[top(aligned(r["result"])) != ref for r, ref in zip(rows, expected, strict=True)]
                      for rows, expected in zip(questions, truth, strict=True)]
        errors = [row["id"] for row, trial in zip(files, mismatches, strict=True) if any(trial)]
        observations = [r for q in questions for r in q]
        row = {"p50_p95_ms": np.quantile([r["ms"] for r in observations], (.5,.95)).tolist(),
               "incremental_peak_p50_bytes": median(r["incremental_peak_bytes"] for r in observations),
               "repeat_misses": sum(map(sum, mismatches)), "source_miss_ids": errors,
               "one_sided_source_limit95": upper_limit(len(errors), total)}
        if arm.endswith("-guard"):
            called = [any(r["close"] for r in source) for source in questions]
            missed_close = [any(incorrect and score["close"] for incorrect, score in zip(wrong, scores, strict=True))
                            for wrong, scores in zip(mismatches, questions, strict=True)]
            row.update({"sources_entering_near_tie_band": sum(called), "near_tie_source_misses": sum(missed_close),
                        "near_tie_upper_limit95": upper_limit(sum(missed_close), sum(called)),
                        "full_replays": sum(r["full_check"] for r in observations)})
        report[arm] = row
    fast = report["agreement-guard"]
    slow = report["full-guard"]
    savings = 1-fast["p50_p95_ms"][1]/slow["p50_p95_ms"][1]
    write_json(output, {"protocol": PROTOCOL, "raw_sha256": signed, "source_groups": total,
                       "repeats_per_source": REPEATS, "measured_p95_saving": savings,
                       "gate": not fast["source_miss_ids"] and savings >= .1,
                       "count_by_domain": dict(Counter(r["domain"] for r in spec["cases"])), "methods": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for phase, fields in (("freeze", ("work", "parent", "policy")), ("summary", ("work", "output"))):
        cmd = sub.add_parser(phase)
        for field in fields:
            cmd.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.work, args.parent, args.policy)
    else:
        summary(args.work, args.output)

#!/usr/bin/env python3
"""Verify paired native tail-window generation and first-token efficiency."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import TAIL_LAYOUTS as LAYOUTS, TAIL_POLICY as TAIL
from kam_native_attention_protocols import TAIL_PROTOCOL as PROTOCOL, TAIL_READERS as MODES
from kam_native_attention_protocols import TAIL_TIMING_QUESTIONS as TIMING_QUESTIONS, TAIL_TIMING_REPEATS as TIMING_REPEATS
from kam_native_attention_protocols import WIDE_TAIL_POLICY, WIDE_TAIL_PROTOCOL, WIDE_TAIL_READERS
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_compact_width import PROTOCOL as PADDED_PROTOCOL
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from prepare_kam_native_generation import CHUNKS, PROTOCOL as NATIVE_PROTOCOL
from summarize_kam_answer_abstention_fit import GROUNDED, receipts
from summarize_kam_candidate_free_deletion import metrics


def load_quality(work, layout, policy, checkpoint, expected, fixture_hash, hashes):
    result = []
    for part, (a, b) in enumerate(CHUNKS):
        seed = checkpoint["seed"]
        if policy in (TAIL, WIDE_TAIL_POLICY):
            prefix = "response-tail" if policy == TAIL else "response-wide-tail"
            name = f"{prefix}-quality-{seed}-{GROUNDED}-{layout}-{part}"
        else:
            base = "compact-width-padding" if layout == "padded" else "native-generation"
            name = f"{base}-eval-{seed}-{GROUNDED}-{part}-{policy}"
        path = work / f"{name}.json"
        raw = read(path)
        hashes[name] = digest(path)
        assert all(raw[k] == v for k, v in checkpoint.items() if k != "protocol")
        assert raw["fit_protocol"] == checkpoint["protocol"]
        assert (raw["width"], raw["batch"], raw["decode_cap"], raw["shard"], raw["test_fixture_sha256"]) == (
            8192, 4, 24, part, fixture_hash)
        if policy in (TAIL, WIDE_TAIL_POLICY):
            window, protocol = (32, PROTOCOL) if policy == TAIL else (256, WIDE_TAIL_PROTOCOL)
            assert (raw["protocol"], raw["layout"], raw["tail_queries"]) == (protocol, layout, window)
            data = raw["outcomes"]
        elif layout == "padded":
            assert raw["protocol"] == PADDED_PROTOCOL and raw["reader"] == policy
            data = raw["results"]
        else:
            assert raw["protocol"] == NATIVE_PROTOCOL and raw["split_policy"] == policy
            data = raw["results"][policy]
        assert data["exact_future_mutation_logits"] == 513024 and len(data["elapsed_seconds_by_batch"]) == (b - a) // 4
        assert [(r["id"], r["status"]) for r in data["records"]] == expected[a:b]
        result.extend(data["records"])
    return metrics(result)


def summarize_timing(work, fixtures, keys, hashes, *, wide=False):
    prefix, selected, modes, limit, protocol = (
        ("response-wide-tail", WIDE_TAIL_POLICY, WIDE_TAIL_READERS, 256, WIDE_TAIL_PROTOCOL) if wide else
        ("response-tail", TAIL, MODES, 32, PROTOCOL))
    buckets = {layout: {m: [] for m in modes} for layout in LAYOUTS}
    for seed in SEEDS:
        path = work / f"{prefix}-timing-{seed}-{GROUNDED}.json"
        raw = read(path)
        hashes[path.stem] = digest(path)
        assert raw["protocol"] == protocol and raw["tail_queries"] == limit
        checkpoint = keys[seed, GROUNDED]
        assert all(raw[k] == v for k, v in checkpoint.items() if k != "protocol")
        assert raw["fit_protocol"] == checkpoint["protocol"] and raw["timing_cap"] == TIMING_REPEATS
        assert (raw["width"], raw["batch"], raw["decode_cap"]) == (8192, 4, 24)
        assert set(raw["timing"]) == set(LAYOUTS)
        for layout, records in raw["timing"].items():
            spec = read(fixtures[layout])
            expected = sorted((r["id"] for r in spec["cases"]),
                              key=lambda k: sha256((PROTOCOL + k).encode()).digest())[:TIMING_QUESTIONS]
            assert records["fixture_sha256"] == digest(fixtures[layout]) and records["case_ids"] == expected
            assert len(records["paired_measurements"]) == 2
            for block in records["paired_measurements"]:
                assert len(block) == TIMING_REPEATS
                for cell in block:
                    assert set(cell) == set(modes)
                    for mode in modes:
                        buckets[layout][mode].append(cell[mode])
    results = {}
    for layout, measurements in buckets.items():
        times = {m: np.asarray([r["seconds"] for r in cells]) for m, cells in measurements.items()}
        peak = {m: np.asarray([r["incremental_peak_bytes"] for r in cells]) for m, cells in measurements.items()}
        assert all(np.isfinite(row).all() and (row > 0).all() for row in (*times.values(), *peak.values()))
        assert all(len(row) == 24 for row in times.values())
        results[layout] = {"paired_groups": 24,
            "latency_seconds_p50_p95": {m: np.quantile(v, [.5, .95]).tolist() for m, v in times.items()},
            "incremental_peak_bytes_median_max": {m: [float(np.median(v)), int(v.max())] for m, v in peak.items()},
            "paired_tail_seconds_ratio_p50_p95": {m: np.quantile(times[selected] / times[m], [.5, .95]).tolist()
                                                  for m in modes if m != selected}}
    return results


def summarize(work, *, padded_only=False):
    fixtures = {k: work / folder / "manifest.json" for k, (folder, _) in LAYOUTS.items()}
    keys, _, hashes = receipts(work, work / "answer-abstention-fit" / "manifest.json")
    timing = summarize_timing(work, fixtures, keys, hashes)
    outcomes = {}
    for layout in (("padded",) if padded_only else LAYOUTS):
        manifest = fixtures[layout]
        cases = read(manifest)["cases"]
        assert len(cases) == 116
        expected = [(r["id"], s) for r in cases for s in CLASSES]
        groups = np.asarray([r["family"] for r in cases])
        masks = {"all": np.ones(len(cases), bool), "two_hop": np.asarray([c["depth"] == 2 for c in cases]),
                 "three_hop": np.asarray([c["depth"] == 3 for c in cases]),
                 "terminal_retained": np.asarray([not c["terminal_missing"] for c in cases])}
        scores = {}
        for policy in MODES:
            per_seed = [load_quality(work, layout, policy, keys[seed, GROUNDED], expected, digest(manifest), hashes)
                        for seed in SEEDS]
            scores[policy] = {name: np.stack([r[name] for r in per_seed]) for name in per_seed[0]}
        outcomes[layout] = {}
        for name, mask in masks.items():
            values = {m: {k: v[:, mask] for k, v in group.items()} for m, group in scores.items()}
            outcomes[layout][name] = {"questions": int(mask.sum()),
                "metrics": {m: {k: {"mean": float(v.mean()), "by_seed": v.mean(axis=1).tolist()} for k, v in d.items()}
                            for m, d in values.items()},
                "tail_minus": {m: {k: continuous_interval(values[TAIL][k] - v, groups[mask]) for k, v in values[m].items()}
                               for m in ("protected", "flash")}}
    primary = outcomes["padded"]["all"]["tail_minus"]["protected"]
    em = primary["answer_em_present"]
    quality_ok = (em["mean_delta"] >= .05 and em["paired_family_bootstrap95_given_seeds"][0] > 0
                  and sum(v > 0 for v in em["by_seed"]) >= 2
                  and primary["pair_correct"]["paired_family_bootstrap95_given_seeds"][0] > -.03)
    timing_ok = timing["padded"]["paired_tail_seconds_ratio_p50_p95"]["protected"][0] <= 1.05
    return {"protocol": PROTOCOL, "quality_gate": quality_ok, "timing_gate": timing_ok,
            "primary_gate": quality_ok and timing_ok, "timing": timing, "outcomes": outcomes, "raw_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--padded-only", action="store_true")
    args = parser.parse_args()
    write_json(args.output, summarize(args.work, padded_only=args.padded_only))

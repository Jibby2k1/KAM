#!/usr/bin/env python3
"""Replay paired QASPER quality and latency across all frozen papers and checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_open_answer import (BATCH, BATCHES_PER_SHARD, BUCKET, DECODE_CAP, OUTPUT_KEYS,
                                          PROTOCOL, READERS, SEEDS)


BOOTSTRAPS = 20000
COHORTS = ("supported_single", "supported_multi", "native_unanswerable")
COMPARISONS = (("tail-32", "protected"), ("tail-256", "protected"), ("tail-256", "tail-32"),
               ("flash", "protected"), ("tail-32", "flash"), ("tail-256", "flash"))
TIMING = ("first_seconds", "generation_seconds", "first_peak_bytes", "generation_peak_bytes", "decode_steps")


def read(path):
    return json.loads(path.read_bytes())


def contrasts(delta, labels):
    generator = np.random.default_rng(731263)
    summed = np.zeros(BOOTSTRAPS)
    for label in np.unique(labels):
        values = delta[:, labels == label].mean(axis=0)
        n = len(values)
        counts = generator.multinomial(n, np.full(n, 1/n), size=BOOTSTRAPS)
        summed += counts @ values
    return {"mean_delta": float(delta.mean()), "by_seed": delta.mean(axis=1).tolist(),
            "paired_paper_bootstrap95_given_seeds": np.quantile(summed/delta.shape[1], (.025, .975)).tolist()}


def latency_ratios(ratio):
    generator = np.random.default_rng(731265)
    samples = generator.integers(ratio.shape[1], size=(4000, ratio.shape[1]))
    replay = np.median(ratio[:, samples], axis=(0, 2))
    return {"median_relative_change": float(np.median(ratio)-1),
            "paired_batch_bootstrap95_given_seeds": (np.quantile(replay, (.025, .975))-1).tolist(),
            "median_relative_change_by_seed": (np.median(ratio, axis=1)-1).tolist()}


def validate_result(row, expected, seed, shard, common, fit):
    assert (row["protocol"], row["split"], row["seed"], row["shard"]) == (PROTOCOL, "test", seed, shard)
    assert all(row[key] == value for key, value in common.items())
    assert row["fit_receipt_sha256"] == digest(fit) and row["adapter_sha256"] == read(fit)["adapter_sha256"]
    assert row["kernel_audit"] is None and len(row["batches"]) == BATCHES_PER_SHARD
    question = [r["question_id"] for r in expected]
    actual = [qid for b in row["batches"] for qid in b["question_ids"]]
    lengths = [n for b in row["batches"] for n in b["prompt_tokens"]]
    assert question == actual and lengths == [r["input_tokens"] for r in expected]
    lookup = {}
    for record in row["records"]:
        assert set(record) == {"question_id", "policy", *OUTPUT_KEYS}
        key = record["question_id"], record["policy"]
        assert key not in lookup and 0 <= record["answer_f1"] <= 1
        assert 0 <= record["tokens"] <= DECODE_CAP and bool(record["cap"]) == (record["tokens"] == DECODE_CAP)
        lookup[key] = record
    assert set(lookup) == {(qid, mode) for qid in question for mode in READERS}
    first = shard * BATCHES_PER_SHARD
    for offset, batch in enumerate(row["batches"]):
        rotation = (first + offset + SEEDS.index(seed)) % len(READERS)
        assert tuple(batch["modes"]) == READERS[rotation:] + READERS[:rotation]
        assert set(batch["telemetry"]) == set(READERS)
        assert batch["buffer_width"] % BUCKET == 0 and 0 <= batch["buffer_width"]-max(batch["prompt_tokens"])-DECODE_CAP < BUCKET
        for mode, timing in batch["telemetry"].items():
            assert set(timing) == set(TIMING)
            assert 0 < timing["first_seconds"] <= timing["generation_seconds"]
            assert 0 < timing["first_peak_bytes"] <= timing["generation_peak_bytes"]
            assert timing["decode_steps"] == max(lookup[qid, mode]["tokens"] + int(not lookup[qid, mode]["cap"])
                                                 for qid in batch["question_ids"])
    return lookup


def panels(work, manifest, pilot):
    cases = read(manifest)["cases"]["test"]
    assert len(cases) == len({row["paper_id"] for row in cases}) == 384
    common = {key: pilot[key] for key in ("gpu", "torch", "transformers", "triton", "runtime_sha256", "manifest_sha256")}
    assert common["manifest_sha256"] == digest(manifest)
    hashes = {manifest.stem: digest(manifest), "dev-731201": digest(work / "dev-731201.json")}
    accumulated, timing = {}, {}
    for seed in SEEDS:
        fit = work / f"answer-abstention-train-{seed}-answer_and_abstention.json"
        hashes[fit.stem] = digest(fit)
        scores, batches = {}, []
        step = BATCH * BATCHES_PER_SHARD
        for shard, at in enumerate(range(0, len(cases), step)):
            path = work / f"test-{seed}-{shard:02d}.json"
            row = read(path)
            hashes[path.stem] = digest(path)
            scores.update(validate_result(row, cases[at:at+step], seed, shard, common, fit))
            batches.extend(row["batches"])
        accumulated[seed], timing[seed] = scores, batches
    return cases, accumulated, timing, hashes, common


def quality_summary(cases, data):
    cohorts = np.asarray([r["cohort"] for r in cases])
    assert all((cohorts == label).sum() == 128 for label in COHORTS)
    answer_types = np.asarray(["+".join(r["answer_types"]) for r in cases])
    values = {policy: {key: np.array([[data[seed][row["question_id"], policy][key] for row in cases]
                                      for seed in SEEDS], dtype=float) for key in OUTPUT_KEYS} for policy in READERS}
    selectors = {"all": np.ones(len(cases), dtype=bool), "supported": cohorts != "native_unanswerable"}
    selectors.update({label: cohorts == label for label in COHORTS})
    selectors.update({kind: answer_types == kind for kind in np.unique(answer_types) if kind != "none"})
    result = {}
    for section, keep in selectors.items():
        if not keep.any():
            continue
        compact = {mode: {key: matrix[:, keep] for key, matrix in fields.items()} for mode, fields in values.items()}
        result[section] = {"papers": int(keep.sum()),
                           "mean": {mode: {key: float(matrix.mean()) for key, matrix in fields.items()}
                                    for mode, fields in compact.items()},
                           "paired": {f"{a}_minus_{b}": {key: contrasts(compact[a][key]-compact[b][key], cohorts[keep])
                                                            for key in ("answer_f1", "answer_em", "abstained")}
                                      for a, b in COMPARISONS}}
        if section == "supported":
            base = compact["protected"]
            transitions = {}
            for mode in READERS[1:]:
                other = compact[mode]
                delta = other["answer_f1"] - base["answer_f1"]
                parts = {}
                for before in (0, 1):
                    for after in (0, 1):
                        mask = (base["abstained"] == before) & (other["abstained"] == after)
                        parts[f"{before}_to_{after}"] = {"seed_papers": int(mask.sum()),
                                                         "contribution": float(np.where(mask, delta, 0).mean())}
                assert np.isclose(sum(p["contribution"] for p in parts.values()), delta.mean())
                transitions[mode] = parts
            result[section]["abstention_transitions_vs_protected"] = transitions
    return result


def timing_summary(timing):
    values = {policy: {key: np.array([[batch["telemetry"][policy][key] for batch in timing[seed]]
                                      for seed in SEEDS], dtype=float) for key in TIMING} for policy in READERS}
    report = {}
    for mode, fields in values.items():
        first = fields["first_seconds"]
        generate = fields["generation_seconds"]
        extra = fields["decode_steps"]-1
        per_step = (generate-first)[extra > 0] / extra[extra > 0]
        report[mode] = {"first_p50": float(np.median(first)), "first_p95": float(np.quantile(first, .95)),
                        "generation_p50": float(np.median(generate)), "generation_p95": float(np.quantile(generate, .95)),
                        "decode_step_p50": float(np.median(per_step)) if per_step.size else None,
                        "first_max_incremental_bytes": int(fields["first_peak_bytes"].max()),
                        "generation_max_incremental_bytes": int(fields["generation_peak_bytes"].max())}
    paired = {f"{a}_minus_{b}": {key: latency_ratios(values[a][key]/values[b][key])
                                 for key in ("first_seconds", "generation_seconds")} for a, b in COMPARISONS}
    width = np.asarray([batch["buffer_width"] for batch in timing[SEEDS[0]]])
    assert all([batch["buffer_width"] for batch in timing[seed]] == width.tolist() for seed in SEEDS)
    bands = {"through_4k": width <= 4096, "over_4k_through_6k": (width > 4096) & (width <= 6144),
             "over_6k_through_8k": width > 6144}
    width_results = {}
    for name, keep in bands.items():
        if keep.any():
            first = {mode: fields["first_seconds"][:, keep] for mode, fields in values.items()}
            width_results[name] = {"batches_per_seed": int(keep.sum()),
                                   "first_p50": {mode: float(np.median(panel)) for mode, panel in first.items()},
                                   "paired_first_relative_change": {
                                       f"{a}_minus_{b}": float(np.median(first[a]/first[b])-1) for a, b in COMPARISONS}}
    return {"batches_per_seed": len(width), "summary": report, "paired": paired, "width_bands": width_results}


def summarize(work, manifest):
    spec = read(manifest)
    assert spec["protocol"] == PROTOCOL
    pilot = read(work / "dev-731201.json")
    assert pilot["split"] == "dev" and len(pilot["kernel_audit"]) == 2
    assert all(set(b["causal_checks"]) == set(READERS) and min(b["causal_checks"].values()) > 0 for b in pilot["batches"])
    cases, data, timing, hashes, runtime = panels(work, manifest, pilot)
    scores, latency = quality_summary(cases, data), timing_summary(timing)
    key = "tail-256_minus_protected"
    f1 = scores["supported"]["paired"][key]["answer_f1"]
    rejection = scores["native_unanswerable"]["paired"][key]["abstained"]
    speed = latency["paired"]["tail-256_minus_flash"]["first_seconds"]
    gate = {"f1_five_point_effect": f1["mean_delta"] >= .05,
            "f1_positive_interval": f1["paired_paper_bootstrap95_given_seeds"][0] > 0,
            "f1_two_positive_seeds": sum(value > 0 for value in f1["by_seed"]) >= 2,
            "native_rejection_noninferiority": rejection["paired_paper_bootstrap95_given_seeds"][0] >= -.05,
            "first_token_five_percent_speedup_vs_flash": speed["median_relative_change"] <= -.05}
    return {"protocol": PROTOCOL, "runtime": runtime, "raw_sha256": hashes, "scores": scores, "timing": latency,
            "primary_checks": gate, "passed": all(gate.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work, args.manifest))

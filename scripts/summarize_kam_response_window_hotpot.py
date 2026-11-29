#!/usr/bin/env python3
"""Replay the locked cross-dataset comparison of both Flash query windows."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_native_attention_protocols import TAIL_POLICY, WIDE_TAIL_POLICY, WIDE_TAIL_READERS
from prepare_kam_evidence_loss import read
from summarize_kam_answer_abstention_fit import GROUNDED, receipts
from summarize_kam_evidence_loss import replay_panel
from summarize_kam_evidence_pins import retrieval_summary

PROTOCOL = "kam-response-window-hotpot-transfer-v1"


def summarize(work):
    manifest = work / "replication-manifest.json"
    spec = read(manifest)
    assert (spec["protocol"], spec["width"]) == ("kam-hotpot-8k-replication-v1", 8192)
    cases = spec["questions"]
    ids = {q["id"] for q in cases}
    assert len(ids) == len(cases) == 256
    fit = work / "answer-abstention-fit" / "manifest.json"
    evidence = read(work / "evidence-manifest.json")
    assert evidence["eval_manifest_sha256"][-1] == digest(manifest)
    assert ids.isdisjoint(q["id"] for q in evidence["questions"])
    assert ids.isdisjoint(q["id"] for q in read(fit)["cases"])
    keys, _, hashes = receipts(work, fit)
    margins, both = {}, {}
    for mode in WIDE_TAIL_READERS:
        raw = []
        for seed in SEEDS:
            path = work / f"response-window-hotpot-{seed}-{GROUNDED}-{mode}.json"
            entry = read(path)
            hashes[path.stem] = digest(path)
            checkpoint = keys[seed, GROUNDED]
            assert entry["fit_protocol"] == checkpoint["protocol"]
            assert all(entry[k] == v for k, v in checkpoint.items() if k != "protocol")
            assert (entry["protocol"], entry["reader"], entry["width"], entry["fixture_sha256"]) == (
                PROTOCOL, mode, 8192, digest(manifest))
            raw.append(entry["outcomes"])
        margins[mode], both[mode] = replay_panel(raw, cases)
    comparisons = ((TAIL_POLICY, "protected"), (WIDE_TAIL_POLICY, "protected"), (WIDE_TAIL_POLICY, TAIL_POLICY),
                   (TAIL_POLICY, "flash"), (WIDE_TAIL_POLICY, "flash"))
    results = retrieval_summary(margins, cases, comparisons)
    linked = np.asarray([q["anchored_foil"] for q in cases], dtype=bool)
    for cohort, mask in (("all", np.ones(256, dtype=bool)), ("linked", linked), ("unlinked", ~linked)):
        for mode, values in both.items():
            results[cohort]["quality"][mode]["both_orders_accuracy"] = float(values[:, mask].mean())
    primary = results["all"]["paired"][f"{TAIL_POLICY}_minus_protected"]["mirrored"]
    decision = (primary["mean_delta"] >= .05 and primary["paired_family_bootstrap95_given_seeds"][0] > 0
                and sum(v > 0 for v in primary["delta_by_seed"]) >= 2)
    return {"protocol": PROTOCOL, "test_size": len(ids), "primary_gate": decision,
            "fixture_sha256": digest(manifest), "results": results, "raw_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))

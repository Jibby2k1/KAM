#!/usr/bin/env python3
"""Check frozen bridge-order receipts and calculate paired generation effects."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_compact_bridge_order import CHUNKS, DIRECTORY, POLICIES, PROTOCOL
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from summarize_kam_answer_abstention_fit import GROUNDED, receipts
from summarize_kam_candidate_free_deletion import metrics


def summarize(work):
    fixture = work / DIRECTORY / "manifest.json"
    spec = read(fixture)
    assert spec["protocol"] == PROTOCOL and spec["compact_reference_sha256"] == digest(
        work / "compact-retrieve-read" / "manifest.json")
    assert spec["exact_token_bag_checks"] == 232 and spec["two_hop_null_checks"] == 116
    assert spec["passage_token_isolation"] and tuple(map(tuple, spec["chunks"])) == CHUNKS
    cases = spec["cases"]
    assert len(cases) == 58 and all(c["depth"] == 3 and c["changed"]["present"] for c in cases)
    unchanged = np.asarray([not c["changed"]["missing"] for c in cases])
    assert spec["changed_contexts"]["missing"] == int((~unchanged).sum())
    families = np.asarray([c["family"] for c in cases])
    expected = [(c["id"], s) for c in cases for s in CLASSES]
    keys, _, hashes = receipts(work, work / "answer-abstention-fit" / "manifest.json")
    results = {}
    for reader in ("protected", "flash"):
        times = {policy: [] for policy in POLICIES}
        both = {policy: [] for policy in POLICIES}
        null_matches = 0
        for seed in SEEDS:
            assembled = {policy: [] for policy in POLICIES}
            for shard, (first, last) in enumerate(CHUNKS):
                path = work / f"compact-bridge-order-eval-{seed}-{GROUNDED}-{shard}-{reader}.json"
                raw = read(path)
                hashes[path.stem] = digest(path)
                assert (raw["protocol"], raw["reader"], raw["shard"], raw["width"], raw["decode_cap"],
                        raw["batch"], raw["test_fixture_sha256"]) == (PROTOCOL, reader, shard, 1024, 24, 4, digest(fixture))
                stamp = keys[seed, GROUNDED]
                assert raw["fit_protocol"] == stamp["protocol"]
                assert all(raw[k] == v for k, v in stamp.items() if k != "protocol")
                assert set(raw["results"]) == set(POLICIES)
                for policy in POLICIES:
                    out = raw["results"][policy]
                    assert out["exact_future_mutation_logits"] == 513024
                    assert len(out["elapsed_seconds_by_batch"]) == (last - first) // 4
                    times[policy].extend(out["elapsed_seconds_by_batch"])
                    assert [(r["id"], r["status"]) for r in out["records"]] == expected[first:last]
                    assembled[policy].extend(out["records"])
            first_arm, second_arm = (assembled[policy] for policy in POLICIES)
            for i in np.flatnonzero(unchanged):
                assert first_arm[2 * i + 1] == second_arm[2 * i + 1]
                null_matches += 1
            for policy in POLICIES:
                both[policy].append(metrics(assembled[policy]))
        scores = {p: {k: np.stack([s[k] for s in items]) for k in items[0]} for p, items in both.items()}
        masks = {"all": np.ones(len(cases), dtype=bool), "both_contexts_changed": ~unchanged,
                 "missing_terminal_present": np.asarray([not c["terminal_missing"] for c in cases])}
        groups = {}
        for name, mask in masks.items():
            a, b = ({k: v[:, mask] for k, v in scores[p].items()} for p in POLICIES)
            groups[name] = {"count": int(mask.sum()),
                "scores": {p: {k: {"mean": float(v.mean()), "by_seed": v.mean(axis=1).tolist()}
                               for k, v in cells.items()} for p, cells in zip(POLICIES, (a, b), strict=True)},
                "chain_vs_swapped": {k: continuous_interval(a[k] - b[k], families[mask]) for k in a}}
        results[reader] = {"subsets": groups, "unperturbed_incomplete_outputs_matched": null_matches,
                           "b4_seconds_p50_p95": {k: np.quantile(v, [.5, .95]).tolist() for k, v in times.items()}}
    primary = results["protected"]["subsets"]["all"]["chain_vs_swapped"]["answer_em_present"]
    passed = (primary["mean_delta"] >= .05 and primary["paired_family_bootstrap95_given_seeds"][0] > 0
              and sum(value > 0 for value in primary["by_seed"]) >= 2)
    return {"protocol": PROTOCOL, "fixture_sha256": digest(fixture), "raw_sha256": hashes,
            "primary_gate": passed, "outcomes": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.work))

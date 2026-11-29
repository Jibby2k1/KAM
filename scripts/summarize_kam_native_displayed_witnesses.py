#!/usr/bin/env python3
"""Join verified candidate literal flags with numeric reader outcomes."""
import argparse
from pathlib import Path

import numpy as np

from audit_kam_native_displayed_witnesses import METHODS, PROTOCOL
from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_evidence_loss import read
from prepare_kam_musique_answerability import CLASSES
from summarize_kam_answer_abstention_fit import GROUNDED
from summarize_kam_candidate_free_deletion import metrics


def outcomes(method, directory, manifest, summary, expected):
    verified = read(summary)["raw_sha256"]
    cases, hashes = [], {}
    for seed in SEEDS:
        if method == "conditioned":
            pattern = f"conditioned-compact-eval-{seed}-{GROUNDED}-*.json"
        elif method == "full":
            pattern = f"native-generation-eval-{seed}-{GROUNDED}-*-protected.json"
        else:
            pattern = f"compact-retrieve-read-eval-{seed}-{GROUNDED}-*-protected.json"
        paths = sorted(directory.glob(pattern))
        assert len(paths) == (4 if method == "full" else 2)
        assembled = []
        for shard, path in enumerate(paths):
            value = digest(path)
            assert value == verified[path.stem]
            hashes[path.stem] = value
            row = read(path)
            assert row["test_fixture_sha256"] == manifest and row["shard"] == shard
            result = row["results"]
            if method == "full":
                result = result["protected"]
            elif method != "conditioned":
                result = result[method]["protected"]
            assembled.extend(result["records"])
        assert [(r["id"], r["status"]) for r in assembled] == expected
        cases.append(metrics(assembled))
    return {k: np.stack([r[k] for r in cases]) for k in cases[0]}, hashes


def summarize(audit, native, compact, conditioned):
    evidence = read(audit)
    assert evidence["protocol"] == PROTOCOL and evidence["frozen_candidate_token_checks"] == 1160
    cases = evidence["cases"]
    assert len(cases) == 116
    expected = [(c["id"], s) for c in cases for s in CLASSES]
    source = native / "native-generation" / "manifest.json"
    spec = read(source)
    assert digest(source) == evidence["fixture_sha256_by_reader"]["full"]
    assert [(c["id"], c["depth"]) for c in spec["cases"]] == [(c["id"], c["depth"]) for c in cases]
    families = np.asarray([c["family"] for c in spec["cases"]])
    groups = {"all": np.ones(len(cases), dtype=bool), "two_hop": np.asarray([c["depth"] == 2 for c in cases]),
              "three_hop": np.asarray([c["depth"] == 3 for c in cases]),
              "terminal_retained": np.asarray([not c["terminal_missing"] for c in spec["cases"]])}
    combined, fingerprint, raw, flags = {}, {audit.stem: digest(audit)}, {}, {}
    scored_metrics = ("answer_em_present", "answer_f1_present", "abstain_missing", "false_abstain_present",
                      "gold_emission_missing", "pair_correct")
    for method in METHODS:
        directory = {"full": native, "conditioned": conditioned}.get(method, compact)
        summary = directory / ("summary.json" if method == "conditioned" else "summary-protected.json")
        raw[method], hashes = outcomes(method, directory, evidence["fixture_sha256_by_reader"][method], summary, expected)
        fingerprint.update(hashes)
        key_list = cases[0]["coverage"]["present"][method]
        flags[method] = {s: {key: np.asarray([c["coverage"][s][method][key] for c in cases]) for key in key_list}
                         for s in CLASSES}
        visible = flags[method]
        intact = visible["present"]["answer_literal_any_candidate"]
        missing = visible["missing"]["answer_literal_any_candidate"]
        masks = groups | {"literal_present_intact": intact, "literal_absent_intact": ~intact,
                          "literal_present_incomplete": missing, "literal_absent_incomplete": ~missing,
                          "all_source_witnesses_intact": visible["present"]["all_source_witnesses"]}
        combined[method] = {name: {"count": int(mask.sum()),
            "witness_availability": {s: {k: float(v[mask].mean()) for k, v in values.items()} for s, values in visible.items()},
            "metrics": {k: float(raw[method][k][:, mask].mean()) for k in scored_metrics}}
            for name, mask in masks.items() if mask.any()}
    differences = {}
    for treatment, control in (("conditioned", "lexical"), ("annotated", "full")):
        a = flags[treatment]["present"]["all_source_witnesses"]
        b = flags[control]["present"]["all_source_witnesses"]
        scopes = {"all": groups["all"], "both_all_source_witnesses": a & b,
                  "new_all_source_witnesses": a & ~b, "lost_all_source_witnesses": b & ~a}
        differences[f"{treatment}_vs_{control}"] = {
            name: {"count": int(mask.sum()), "paired": {
                k: continuous_interval(raw[treatment][k][:, mask] - raw[control][k][:, mask], families[mask])
                for k in scored_metrics}}
            for name, mask in scopes.items() if mask.any()}
    return {"protocol": PROTOCOL, "raw_sha256": fingerprint, "results": combined, "matched_differences": differences}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "native", "compact", "conditioned", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    write_json(args.output, summarize(args.audit, args.native, args.compact, args.conditioned))

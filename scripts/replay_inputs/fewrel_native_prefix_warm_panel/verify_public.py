#!/usr/bin/env python3
"""Verify an independently timed FewRel panel without reading blind source data."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parent
ANCESTOR = BASE.parent / "fewrel_native_prefix"
RESULT = BASE.parents[2] / "results/general_benchmarks_evidence_loss/ld-fewrel-native-prefix-warm-panel.json.gz"
ARMS = ("full-batch", "prefix-batch")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def encoded(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def check_sources():
    source = {name: BASE / name for name in ("panel.py", "protocol.json", "design-lock.json", "execution-lock.json")}
    source.update({"ancestor-native.py": ANCESTOR / "native.py", "ancestor-protocol.json": ANCESTOR / "protocol.json"})
    lock = read(source["execution-lock.json"])
    for name, path in source.items():
        if name != "execution-lock.json":
            require(digest(path.read_bytes()) == lock["files"][name], f"Frozen source mismatch for {name}")
    require(digest(source["protocol.json"].read_bytes()) ==
            read(source["design-lock.json"])["protocol_sha256"], "Prospective protocol mismatch")
    return source, lock


def audit(report, lock):
    require(report["execution_lock_sha256"] == digest((BASE / "execution-lock.json").read_bytes()),
            "Original execution closure mismatch")
    require(report["protocol_sha256"] == digest((BASE / "protocol.json").read_bytes()), "Original design mismatch")
    require(all(report["runtime"][key] == value for key, value in lock["runtime_metadata"].items()), "Framework mismatch")
    panel = report["frozen_blind_panel"]
    require(digest(encoded(panel)) == lock["files"]["panel-receipt.json"]
            and panel["panel_sha256"] == lock["files"]["panel.private.json"], "Private panel commitments mismatch")
    require(panel["unique_blind_pairs"] == panel["natural_quartets"] == 12
            and panel["unique_presentations"] == report["total_unique_natural_presentations"] == 48,
            "Natural timing sample size changed")
    require(panel["family_and_variant_counts"] == {
        k: {"anonymized": 2, "literal": 2} for k in ("creation", "institution", "place")
    }, "Natural panel stratification changed")
    require(panel["prototype_pair_source_quartets_and_variants_excluded"]
            and not any(panel[k] for k in ("natural_output_files_opened_for_selection", "gold_label_files_opened_for_selection")),
            "Original prototype exclusion or no-outcome selection mismatch")
    require(report["labels_or_original_score_outputs_read"] == 0, "Original data custody changed")
    rows = report["per_quartet"]
    require([row["anonymous_quartet_ordinal"] for row in rows] == list(range(12)), "Missing anonymous quartet")
    pooled_ratios = []
    for row in rows:
        times = row["timing_blocks_by_arm"]
        require(all(len(times[arm]) == 8 for arm in ARMS), "Timing block cardinality mismatch")
        require(all(t["decision_mismatches"] == 0 for arm in ARMS for t in times[arm]), "Non-exact timed output")
        ratios = [b["seconds"] / a["seconds"] for a, b in zip(times[ARMS[0]], times[ARMS[1]])]
        pooled_ratios.append(median(ratios))
        require(ratios == row["paired_prefix_over_full_ratios"]
                and median(ratios) == row["paired_median_prefix_over_full_ratio"], "Paired ratio arithmetic mismatch")
        require(sum(r <= .85 for r in ratios) == row["registered_blocks_under_point_85"] == 8
                and row["individual_speed_gate"], "Quartet timing gate mismatch")
        for arm in ARMS:
            require(median(t["seconds"] for t in times[arm]) == row["median_seconds_by_arm"][arm],
                    "Observed elapsed median mismatch")
            values = [t["active_peak_increment_bytes"] for t in times[arm]]
            require(median(values) == row["median_active_peak_increment_bytes"][arm]
                    and max(values) == row["maximum_active_peak_increment_bytes"][arm], "Observed memory summary mismatch")
        require(row["warm_prefix_decision_mismatches"] == row["full_head_decision_mismatches"] == 0
                and row["full_head_bit_equal_A_B_elements"] == 8, "Head and warm exact comparisons changed")
    require(median(pooled_ratios) == report["panel_equal_quartet_weight_median_ratio"], "Overall paired ratio mismatch")
    require(report["quartets_clearing_prespecified_speed_gate"] == 12 and report["natural_prefix_adoption_gate"]
            and report["exact_decision_and_tie_gate"], "Natural adoption gate mismatch")
    require(report["last_hidden_head_check_bit_equal_elements"] == report["last_hidden_head_check_total_elements"] == 96,
            "Last-hidden bit comparison count mismatch")


def main():
    _, lock = check_sources()
    manifest = read(BASE / "publication-manifest.json")
    for name, checksum in manifest["source_sha256"].items():
        require(digest((BASE / name).read_bytes()) == checksum, f"Public package source mismatch for {name}")
    compressed = RESULT.read_bytes()
    require(digest(compressed) == manifest["compressed_sha256"], "Compressed aggregate changed")
    raw = gzip.decompress(compressed)
    require(digest(raw) == manifest["expanded_sha256"], "Expanded aggregate changed")
    context = read(BASE / "run-context.json")
    require(context["original_aggregate_sha256"] == digest(raw)
            and context["registered_execution_lock_sha256"] == digest((BASE / "execution-lock.json").read_bytes())
            and context["gold_label_files_opened"] == context["original_score_output_files_opened"] == 0
            and context["raw_prompt_or_case_records_in_publication"] == 0, "Clean-run provenance changed")
    audit(json.loads(raw), lock)
    print("Independent FewRel warm timing, memory peaks, and exact decision and bit checks verified.")


if __name__ == "__main__":
    main()

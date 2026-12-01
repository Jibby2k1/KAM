#!/usr/bin/env python3
"""Recompute all per-cell gates from the generated A/B timing receipt."""

import gzip
import importlib.util
import json
from pathlib import Path
from statistics import median


BASE = Path(__file__).resolve().parent
PRIOR = BASE.parent / "fewrel_native_prefix_localize"
RESULT = BASE.parents[2] / "results/general_benchmarks_evidence_loss/ld-fewrel-native-prefix-choice-timing.json.gz"
spec = importlib.util.spec_from_file_location("public_localize_verify", PRIOR / "verify_public.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
read, require, digest = prior.read, prior.require, prior.digest


def checked_sources():
    leaves = ("choice_timing.py", "protocol.json", "design-lock.json", "execution-lock.json")
    source = {name: BASE / name for name in leaves}
    plan = read(source["protocol.json"])
    for name, expected in read(source["execution-lock.json"])["files"].items():
        require(digest(source[name].read_bytes()) == expected, "timing source lock changed")
    require(read(source["design-lock.json"])["protocol_sha256"] == digest(source["protocol.json"].read_bytes()),
            "timing protocol lock changed")
    closure = prior.checked_sources()
    raw_prior = gzip.decompress(prior.RESULT.read_bytes())
    for name, expected in plan["dependencies"].items():
        raw = raw_prior if name == "aggregate.json" else closure[0][name].read_bytes()
        require(digest(raw) == expected, "prerequisite localization receipt changed")
    prior.audit(json.loads(raw_prior), json.loads(closure[4]), closure[-1])
    return source, closure, raw_prior, plan


def check_output(check, width):
    require(check["AB_elements"] == width * 2 and 0 <= check["AB_bits_equal"] <= width * 2
            and check["choice_or_tie_changes"] == check["tie_status_changes"] == check["non_tied_choice_changes"] == 0
            and check["reference_ties"] == check["proposal_ties"] == 0
            and check["minimum_absolute_reference_margin"] > 0, "paired numerical counts changed")
    return check["AB_elements"] - check["AB_bits_equal"]


def audit(report, plan):
    require(report["execution_lock_sha256"] == digest((BASE / "execution-lock.json").read_bytes())
            and report["natural_inputs_read"] == 0 and report["timed_cells"] == 6
            and report["warm_decision_gate"] and report["raw_cache_gate"], "measured panel or source changed")
    raw = report["raw_cache_boundary"]
    require(len(raw) == 6 and sum(r["raw_elements"] for r in raw) == 1089536
            and all(r["position_and_active_capacity_exact"] and not r["raw_changes_to_repeated"]
                    and r["raw_changes_to_pinned_oneshot_when_batch4"] in (None, 0) for r in raw), "cache fixture changed")
    cfg = plan["timing"]
    arms, count = cfg["arms"], cfg["paired_blocks"]
    order = report["timing_order"]
    require(len(order) == count and all(sorted(x["cell"] for x in block) == list(range(6))
            and all(sorted(x["arms"]) == sorted(arms) for x in block) for block in order), "matched block schedule changed")
    before, timed, expected = report["warm_comparisons"], report["cells"], plan["cells"]
    require(len(before) == len(timed) == len(expected) == 6, "registered shape count changed")
    warm_changes = timed_changes = timed_bits = 0
    largest_logit = largest_margin = 0.0
    passes = []
    for ref, row, shape in zip(before, timed, expected):
        require(all(row[k] == ref[k] == v for k, v in shape.items()), "registered shape changed")
        width = shape["batch"]
        require(len(ref["paired"]) == 2 and set(ref["within_arm"]) == set(arms), "warm replicate missing")
        warm_changes += sum(check_output(x, width) for x in ref["paired"])
        require(not any(check_output(x, width) for x in ref["within_arm"].values()), "same-arm warm bit change")
        full, reuse = [row["timing_by_arm"][arm] for arm in arms]
        pair = row["paired_output"]
        require(len(full) == len(reuse) == len(pair) == count, "paired blocks missing")
        require(not any(check_output(x["against_same_arm_warm"], width) for x in full + reuse),
                "same-arm timed bit change")
        timed_changes += sum(check_output(x, width) for x in pair)
        timed_bits += sum(x["AB_elements"] for x in pair)
        largest_logit = max(largest_logit, max(x["maximum_absolute_AB_logit_difference"] for x in pair))
        largest_margin = max(largest_margin, max(x["maximum_absolute_AB_margin_difference"] for x in pair))
        elapsed = [b["seconds"] / a["seconds"] for a, b in zip(full, reuse)]
        peaks = [b["active_peak_increment_bytes"] / a["active_peak_increment_bytes"] for a, b in zip(full, reuse)]
        blocks = sum(x <= cfg["time_ratio_ceiling"] for x in elapsed)
        speed = median(elapsed) <= cfg["time_ratio_ceiling"] and blocks >= cfg["minimum_blocks_with_required_saving"]
        memory = median(peaks) <= cfg["memory_ratio_ceiling"]
        require(row["paired_elapsed_ratios"] == elapsed and row["paired_incremental_peak_ratios"] == peaks
                and row["median_elapsed_ratio"] == median(elapsed) and row["median_incremental_peak_ratio"] == median(peaks)
                and row["elapsed_blocks_meeting_saving"] == blocks and row["timed_decision_gate"]
                and row["time_gate"] == speed and row["memory_gate"] == memory
                and row["practical_cell_gate"] == (speed and memory), "derived per-cell gate mismatch")
        passes.append(speed and memory)
    require((warm_changes, timed_changes, timed_bits, largest_logit, largest_margin) ==
            (42, 126, 336, 0.1875, 0.1875), "raw A/B headline mismatches changed")
    require(passes == [False, True, True, True, False, False] and report["all_timed_choices_and_ties_exact"]
            and not report["all_practical_cells"] and not report["all_high_overlap_practical_cells"],
            "final registered inference gates changed")


def main():
    _, _, _, plan = checked_sources()
    manifest = read(BASE / "publication-manifest.json")
    for name, expected in manifest["source_sha256"].items():
        require(digest((BASE / name).read_bytes()) == expected, "released source changed")
    packed = RESULT.read_bytes()
    raw = gzip.decompress(packed)
    require(digest(packed) == manifest["aggregate_gzip_sha256"] and digest(raw) == manifest["aggregate_raw_sha256"],
            "compressed or raw generated receipt changed")
    audit(json.loads(raw), plan)
    print("Verified 168 exact decisions, 126 raw logit changes, and three of six practical timing passes.")


if __name__ == "__main__":
    main()

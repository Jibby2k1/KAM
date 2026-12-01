#!/usr/bin/env python3
"""Verify the generated three-way localization and ancestor closure."""

import gzip
import importlib.util
import json
from pathlib import Path


BASE = Path(__file__).resolve().parent
PRIOR = BASE.parent / "fewrel_native_prefix_crossover"
RESULT = BASE.parents[2] / "results/general_benchmarks_evidence_loss/ld-fewrel-native-prefix-localize.json.gz"
spec = importlib.util.spec_from_file_location("public_crossover_verify", PRIOR / "verify_public.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
read, require, digest = prior.read, prior.require, prior.digest


def checked_sources():
    source = {name: BASE / name for name in ("localize.py", "protocol.json", "design-lock.json", "execution-lock.json")}
    plan = read(source["protocol.json"])
    for name, expected in read(source["execution-lock.json"])["files"].items():
        require(digest(source[name].read_bytes()) == expected, "localizer source lock mismatch")
    require(read(source["design-lock.json"])["protocol_sha256"] == digest(source["protocol.json"].read_bytes()),
            "localizer protocol lock mismatch")
    ancestor, earlier, warm, lowcopy_result, prior_plan = prior.checked_sources()
    prior_result = prior.RESULT.read_bytes()
    prior_sources = ancestor | {"aggregate.json": prior.RESULT}
    for name, expected in plan["ancestor_files"].items():
        require(digest(prior_sources[name].read_bytes()) == expected, "strict-admission artifact lock mismatch")
    prior.audit(json.loads(prior_result), prior_plan)
    return source, ancestor, earlier, warm, prior_result, lowcopy_result, plan


def exact(row):
    return (row["AB_bits_equal"] == row["AB_elements"] and row["choice_or_tie_changes"] == 0
            and row["maximum_absolute_AB_logit_difference"] == 0
            and row["maximum_absolute_AB_margin_difference"] == 0)


def audit(report, previous, plan):
    require(report["execution_lock_sha256"] == digest((BASE / "execution-lock.json").read_bytes())
            and report["natural_inputs_read"] == 0 and report["no_timing_or_memory_calls"] is True,
            "localization trial scope changed")
    counts = {"all_three_bit_equal": 0, "only_full_to_stock_mismatch": 0, "stock_to_one_shot_mismatch": 0}
    matched = elements = ties = changes = 0
    max_logit = max_margin = 0.0
    min_margin = float("inf")
    core = {"padded_full_to_stock_repeated", "stock_repeated_to_one_shot", "padded_full_to_one_shot"}
    b4 = {"ancestral_repeated_to_general_stock", "ancestral_one_shot_to_general_one_shot"}
    require(len(report["cells"]) == len(previous["verification_only"]) == 8, "generated shape count changed")
    for row, old in zip(report["cells"], previous["verification_only"]):
        require(all(row[key] == old[key] for key in ("batch", "total_tokens", "shared_tokens")),
                "generated shape changed")
        repeats = row["route_comparisons"]
        require(len(repeats) == plan["measure"]["repetitions"] == 2 and repeats[0] == repeats[1]
                and all(exact(x) for x in row["same_route_repetition"].values()), "repetition changed")
        full, stock, one_shot = (repeats[0][k] for k in
                                ("padded_full_to_stock_repeated", "stock_repeated_to_one_shot", "padded_full_to_one_shot"))
        require(repeats[0].keys() == (core | b4 if row["batch"] == 4 else core), "registered route missing")
        if row["batch"] == 4:
            require(all(exact(repeats[0][route]) for route in b4), "batch-four native path changed")
        require(all(one_shot[k] == old["warm"][k] for k in old["warm"]), "prior strict bit gate did not reproduce")
        require(full == one_shot, "padded-to-prefix mismatch behavior changed by the storage rewrite")
        if not exact(stock):
            counts["stock_to_one_shot_mismatch"] += 1
        elif not exact(full):
            counts["only_full_to_stock_mismatch"] += 1
        else:
            counts["all_three_bit_equal"] += 1
        require(all(x["AB_elements"] == row["batch"] * 2
                    and x["choice_or_tie_changes"] == x["tie_status_changes"] + x["non_tied_choice_changes"]
                    for x in list(repeats[0].values()) + list(row["same_route_repetition"].values())),
                "logical comparison counts changed")
        matched += full["AB_bits_equal"]
        elements += full["AB_elements"]
        max_logit = max(max_logit, full["maximum_absolute_AB_logit_difference"])
        max_margin = max(max_margin, full["maximum_absolute_AB_margin_difference"])
        min_margin = min(min_margin, full["minimum_absolute_reference_margin"])
        ties += sum(x["reference_ties"] + x["proposal_ties"] for x in repeats[0].values())
        changes += sum(x["choice_or_tie_changes"] for x in repeats[0].values())
    require(counts == report["route_attribution_counts"] ==
            {"all_three_bit_equal": 2, "only_full_to_stock_mismatch": 6, "stock_to_one_shot_mismatch": 0},
            "numerical attribution totals changed")
    require((matched, elements, max_logit, max_margin, min_margin, ties, changes) ==
            (40, 72, 0.125, 0.1875, 2.875, 0, 0), "headline numerical totals changed")
    require(all(report[k] is True for k in ("all_choices_and_ties_exact", "logical_cache_bits_reproduced",
                                           "older_admission_bit_counts_reproduced",
                                           "eligible_for_separate_choice_only_timing_protocol")),
            "localization admission fields changed")


def main():
    _, _, _, _, previous, _, plan = checked_sources()
    manifest = read(BASE / "publication-manifest.json")
    for name, expected in manifest["source_sha256"].items():
        require(digest((BASE / name).read_bytes()) == expected, "public source hash mismatch")
    packed = RESULT.read_bytes()
    raw = gzip.decompress(packed)
    require(digest(packed) == manifest["aggregate_gzip_sha256"] and digest(raw) == manifest["aggregate_raw_sha256"],
            "public aggregate hash mismatch")
    audit(json.loads(raw), json.loads(previous), plan)
    print("Verified six shared-prefill-associated bit changes, zero storage-associated changes, and zero choice or tie changes.")


if __name__ == "__main__":
    main()

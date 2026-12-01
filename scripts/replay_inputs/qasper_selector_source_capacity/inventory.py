#!/usr/bin/env python3
"""Count already-used QASPER paper metadata and old-edit residual upper bounds."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


FIELDS = ("paper_id", "question_id", "question_surface_sha256", "input_sha256")
BANNED_CASE_FIELDS = {"answer", "answers", "gold", "question", "qas", "ids", "views", "text", "full_text"}


def inventory(root):
    paths = root / "results/general_benchmarks_evidence_loss"
    digests = {}

    def data(name):
        raw = (paths / name).read_bytes()
        digests[name] = sha256(raw).hexdigest()
        return json.loads(raw)

    def cases(rows):
        assert isinstance(rows,list) and all(not set(row) & BANNED_CASE_FIELDS for row in rows)
        return rows

    source = data("qasper-open-feasibility.json")
    open_out = data("qasper-open-selection.json")
    assert open_out["feasibility_sha256"] == digests["qasper-open-feasibility.json"]
    open_roster = cases([row for group in open_out["cohorts"].values() for row in group])
    abstention = data("qasper-abstention-manifest.json")
    suff = data("qasper-sufficiency-manifest.json")
    assert abstention["source_inputs"] == suff["source_inputs"] == source["inputs"]
    assert set(suff["prior_sha256"].values()).issuperset({digests["qasper-abstention-manifest.json"]})
    qualified = {"open_answer_eval":open_roster,
                 "abstention_calibration":cases(abstention["cases"]["dev"]),
                 "abstention_eval":cases(abstention["cases"]["test"]),
                 "sufficiency_train":cases(suff["cases"]["train"]),
                 "sufficiency_calibration":cases(suff["cases"]["calibration"]),
                 "sufficiency_eval":cases(suff["cases"]["test"])}
    pairwise = {}
    for field in FIELDS:
        observed = {name:{row[field] for row in rows} for name,rows in qualified.items()}
        assert all(len(observed[name]) == len(rows) for name, rows in qualified.items())
        pairwise[field] = {"distinct_in_public_union":len(set().union(*observed.values())),
                           "maximum_cross_group_overlap":max(len(a&b) for a,b in combinations(observed.values(),2))}
    assert all(meta["distinct_in_public_union"] == 968 and meta["maximum_cross_group_overlap"] == 0 for meta in pairwise.values())
    open_ids = {row["paper_id"] for row in open_roster}
    layout = data("qasper-layout-manifest.json")
    copy = data("qasper-copy-manifest.json")
    assert copy["move_manifest_sha256"] == digests["qasper-layout-manifest.json"]
    ragged = data("qasper-ragged-cache-manifest.json")
    verified = data("qasper-verified-cache-manifest.json")
    long = data("qasper-verified-cache-long-manifest.json")
    derived = {"layout_move":cases(layout["cases"]),"layout_tail_copy":cases(copy["choice"]),
               "ragged_cache":cases(ragged["cases"]),"verified_cache":cases(verified["cases"]),
               "verified_cache_long":cases(long["cases"])}
    public_ids = {row["paper_id"] for panel in qualified.values() for row in panel}
    suff_ids = {row["paper_id"] for phase in suff["cases"].values() for row in phase}
    nested = {}
    for name, rows in derived.items():
        papers = {row["paper_id"] for row in rows}
        nested[name] = {"record_count":len(rows),"unique_papers":len(papers),
                        "within_open_eval":len(papers&open_ids),"within_sufficiency":len(papers&suff_ids),
                        "outside_public_union":len(papers-public_ids)}
    assert all(row["outside_public_union"]==0 for row in nested.values())

    audited = qualified["sufficiency_train"] + qualified["sufficiency_calibration"] + qualified["sufficiency_eval"]
    assert len(suff["cases"]) == 3 and len(audited) == 264
    recorded_summary = {}
    for view in ("dev","train","test"):
        scope = [row for row in audited if row["source"]==view]
        kind = {}
        for crop in (False,True):
            prefix = f"{view}/"
            mode = str(crop)
            eligible = suff["candidate_papers"][f"{prefix}paired/{mode}"]
            consumed = sum(row["cropped"] is crop and "edit_ranges" in row for row in scope)
            any_supported = eligible + suff["candidate_papers"][f"{prefix}other_supported/{mode}"]
            used_support = sum(row["cropped"] is crop and row["cohort"] == "supported" for row in scope)
            any_native = suff["candidate_papers"][f"{prefix}native/{mode}"]
            used_native = sum(row["cropped"] is crop and row["cohort"] == "native_unanswerable" for row in scope)
            assert consumed <= eligible and used_support <= any_supported
            kind["cropped" if crop else "full"] = {"historic_paired_candidates":eligible,"used_known_paired_candidates":consumed,
                    "remaining_prior_exact_pair_upper_bound":eligible-consumed,
                    "loose_supported_candidate_upper_bound_in_existing_census":any_supported-used_support,
                    "native_null_candidate_upper_bound_in_existing_census":any_native-used_native}
        recorded_summary[view] = kind
    old_cap = sum(s["full"]["remaining_prior_exact_pair_upper_bound"] for s in recorded_summary.values())
    expanded_cap = old_cap + sum(s["cropped"]["remaining_prior_exact_pair_upper_bound"] for s in recorded_summary.values())
    assert (old_cap, expanded_cap) == (27,42)
    assert all(record["native_null_candidate_upper_bound_in_existing_census"]==0 for s in recorded_summary.values() for record in s.values())
    return {"protocol":"kam-qasper-gate-metadata-exclusion-inventory-v1",
            "input_artifact_sha256":digests,"public_roster_counts":{name:len(rows) for name,rows in qualified.items()},
            "identity_disjointness_checks":pairwise,"derived_manifest_paper_overlap":nested,
            "historical_sufficiency_prior_distinct_exclusions":suff["prior_papers"],
            "known_reserved_articles_after_sufficiency":suff["prior_papers"]+len(audited),
            "unused_upper_bounds_conditional_on_old_edit_gate":recorded_summary,
            "full_exact_old_edit_rule_max_remaining":old_cap,"allow_crop_exact_old_edit_rule_max_remaining":expanded_cap,
            "minimum_article_groups_required":{"calibration":24,"evaluation":32,"total":56},
            "minimum_two_donor_pairs_required":{"calibration":48,"evaluation":64,"total":112},
            "eligible_two_donor_groups_certified_from_public_metadata":False,"prior_exact_edit_eligibility_cannot_fill_required_total":expanded_cap<56,
            "excluded_private_answer_query_and_decoder_outcomes":True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("verification requires active assertions")
    print(json.dumps(inventory(args.repo),indent=2,sort_keys=True))

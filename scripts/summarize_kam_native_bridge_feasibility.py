#!/usr/bin/env python3
"""Release aggregate-only evidence from the score-blind bridge feasibility audits."""

import argparse
import hashlib
import json
from pathlib import Path


INPUTS = {
    "musique_capacity": "source-only-feasibility.json",
    "twowiki_capacity": "twowiki-source-only-feasibility.json",
    "packed_manifest": "exact/manifest.json",
    "reciprocal_review": "exact/semantic-review.json",
    "natural_capacity": "repair-full/full-native-feasibility.json",
    "natural_review": "repair-full/natural-blind-review-summary.json",
}
PROTOCOL = "kam-ld04-native-bridge-feasibility-release-v1"


def load_inputs(work):
    data, pins = {}, {}
    for name, relative in INPUTS.items():
        raw = (work / relative).read_bytes()
        data[name] = json.loads(raw)
        pins[name] = hashlib.sha256(raw).hexdigest()
    return data, pins


def summarize(work, output):
    data, pins = load_inputs(work)
    musique = data["musique_capacity"]
    twowiki = data["twowiki_capacity"]
    packed = data["packed_manifest"]
    reviewed = data["reciprocal_review"]
    capacity = data["natural_capacity"]
    natural_review = data["natural_review"]
    assert packed["feasibility_only"] and capacity["touched_no_scores"]
    assert packed["source_receipt_sha256"] == capacity["source_receipt_sha256"] == pins["twowiki_capacity"]
    assert packed["source_sha256"] == twowiki["source_sha256"] == capacity["source_sha256"]
    assert packed["tokenizer_sha256"] == twowiki["tokenizer_sha256"] == capacity["tokenizer_sha256"]
    assert packed["archived_placement_manifest_sha256"] == musique["old_ld04_manifest_sha256"]
    assert reviewed["manifest_sha256"] == pins["packed_manifest"]
    assert reviewed["literal_endpoint_links_match"] and not reviewed["passed"]
    assert not natural_review["model_outcomes_queried"] and not natural_review["passes_every_sampled_question"]
    assert capacity["existing_path_target"] == packed["required_families"]
    splits = ("development", "evaluation")
    candidates = {
        split: [row for row in twowiki["capacity_by_relation_path"] if row["allocated"] == split]
        for split in splits
    }
    baseline_capacity = {
        split: {
            "source_token_feasible_typed_paths": len(candidates[split]),
            "source_token_feasible_reciprocal_pairs": sum(row["reciprocal_pairs"] for row in candidates[split]),
            "selected_typed_paths": packed["counts"][split]["families"],
            "selected_questions": packed["counts"][split]["questions"],
        }
        for split in splits
    }
    required = packed["required_families"]
    shortfall = {
        split: required[split] - capacity["capacity"][split]["relation_paths"]
        for split in splits
    }
    assert all(gap > 0 for gap in shortfall.values())
    review_pins = {key: reviewed[key] for key in (
        "review_packet_sha256", "sealed_rubric_sha256", "independent_blind_reviews_sha256",
    )}
    natural_review_pins = {key: natural_review[key] for key in (
        "packet_sha256", "key_sha256", "independent_review_sha256",
    )}
    report = {
        "protocol": PROTOCOL,
        "decision": "source_qualification_failed_keep_gpu_and_placement_sealed",
        "model_inference_performed": False,
        "archived_placement_use": "Source-only reservation inventory",
        "aggregate_input_sha256": pins,
        "source_pins": {
            "archived_musique_placement_manifest_sha256": packed["archived_placement_manifest_sha256"],
            "musique_publisher_archive_sha256": musique["publisher_source_sha256"],
            "twowiki_source_sha256": twowiki["source_sha256"],
            "llama_tokenizer_sha256": packed["tokenizer_sha256"],
            "reciprocal_builder_sha256": packed["builder_sha256"],
            "typed_source_audit_sha256": packed["source_audit_sha256"],
            "natural_predicate_rules_sha256": capacity["scoring_rule_source_sha256"],
            "natural_full_source_sweep_sha256": capacity["sweep_sha256"],
        },
        "musique_strict_reciprocal_path_capacity": {
            split: musique["by_split"][split]["selected_families"] for split in splits
        },
        "reciprocal_token_fixture": {
            "capacity": baseline_capacity,
            "fixed_bridge_sites": packed["max_forward_width_and_fixed_bridge_sites"],
            "reserved_answer_tokens": packed["reserved_answer_tokens"],
            "matched_source_selection": "One reciprocal pair per typed path with distinct source titles and questions",
            "controlled_counterfactual": "Anchor-only edit and an equal-token-multiset control that exchanges predicate and irrelevant index roles",
            "independent_blind_review": {
                "questions": reviewed["reviewed_questions"],
                "unflagged_all_four_variants": reviewed["unflagged_all_four_variants"],
                "by_condition": reviewed["counts"],
                "support_qualification_passed": reviewed["passed"],
                **review_pins,
            },
        },
        "native_bridge_withholding_repair": {
            "strict_screened_rows": capacity["eligibility_counts"]["eligible"],
            "excluded_previously_reviewed_typed_paths": capacity["previously_reviewed_paths_excluded"],
            "cohort_split": capacity["cohort_split"],
            "eligibility_rule": "One explicit native earlier predicate and one explicit native terminal predicate after prior exclusions, with distinct identities and token-length-matched native alternatives",
            "capacity": capacity["capacity"],
            "registered_path_targets": required,
            "typed_path_shortfall": shortfall,
            "independent_blind_review": {
                "questions": natural_review["reviewed_questions"],
                "unflagged_both_variants": natural_review["clean_both_states"],
                "by_condition": natural_review["counts"],
                "support_qualification_passed": natural_review["passes_every_sampled_question"],
                **natural_review_pins,
            },
        },
    }
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.work, args.output)

"""Verify public counts from the fresh training-only ContractNLI local review."""
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    scope = Path(__file__).resolve().parent
    repo = scope.parents[2]
    outcome = repo / "results/general_benchmarks_evidence_loss/ld-contractnli-fresh-context-review.json"
    for relative, pin in read(scope / "manifest.json").items():
        assert digest(repo / relative) == pin
    preparation = read(scope / "aggregate-receipt.json")
    verification = read(scope / "verification.json")
    result = read(outcome)
    assert preparation["plan_sha256"] == digest(scope / "plan.json") == result["plan_sha256"]
    assert result["preparation_sha256"] == digest(scope / "aggregate-receipt.json")
    assert verification["verified"] and verification["source_geometry_replay_matched_frozen_plus_eight"]
    assert verification["geometry_rows"] == preparation["geometry_candidate_rows_after_family_hypothesis_band_dedup"] == 127
    assert verification["items_per_packet"] == preparation["spans_per_reader"] == 24
    assert preparation["selected_hypotheses"] == 4 and preparation["unique_selected_families"] == 8
    assert preparation["selected_families_by_publisher_class"] == {"Entailment": 4, "Contradiction": 4}
    assert preparation["external_text_transfers"] == preparation["publisher_development_or_test_members_opened"] == 0
    assert result["source_only_publisher_train"] and not result["human_experts_or_context_review_used"]
    assert not result["native_notmentioned_or_model_performance_scored"]
    stats = result["semantic_families"]
    assert stats["Entailment"]["all_conditions_for_local_family"] == 2
    assert stats["Contradiction"]["all_conditions_for_local_family"] == 0
    assert stats["Contradiction"]["both_reviewers_witness_expected"] == 0
    assert stats["overall"]["both_reviewers_witness_expected"] == 3
    assert stats["overall"]["both_reviewers_both_donors_irrelevant"] == 5
    assert stats["overall"]["donors_both_irrelevant"] == 12
    for field, value in stats["overall"].items():
        assert value == stats["Entailment"][field] + stats["Contradiction"][field]
    assert result["inter_review_votes"] == {"exact_agreement": 23, "items": 24}
    assert all(sum(histogram.values()) == 24 for histogram in result["per_reviewer_tag_histograms"].values())
    assert result["pooled_vote_usage_by_excerpt_role"]["witness"] == {"entails": 10, "relevant-nondecisive": 6}
    print("Verified two passing entailment families, zero contradiction witnesses, and blinded training-only scope.")


if __name__ == "__main__":
    main()

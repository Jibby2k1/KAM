"""Verify the independent Wiktext source and generated timing decisions."""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {
    "qualification.json": "02cbad09e842e0307fa3e2a61a53b1a33310d632f37e5b15307608a0f07ee14f",
    "generated-admission.json": "b8634d339e1532d81fd23b71aa5d7c59ff5f4533a90c2792e67aeb6ec75f98bb",
}


def load(name):
    raw = (ROOT / "receipts" / name).read_bytes()
    assert sha256(raw).hexdigest() == PINS[name]
    return json.loads(raw)


def main():
    assert __debug__
    source = load("qualification.json")
    compute = load("generated-admission.json")
    assert source["status"] == "qualified_source_only" and source["global_fresh_window_gate_passed"]
    assert source["exact_role_and_aligned_prior_window_overlap"] == 0
    assert not source["held_text_written"] and source["model_outcomes_opened"] == 0
    assert source["development_components"] == source["held_components"] == 256
    assert source["train_windows"] == 160000 and source["train_components_used"] == 1109
    c = source["global_occurrence_census"]
    removed = (c["candidate_occurrences_in_repeated_candidate_digests"] +
               c["candidate_occurrences_matching_aligned_prior"] - c["candidate_occurrences_matching_both_exclusions"])
    assert removed == c["rejected_candidate_occurrences_union"] == 46618
    assert c["candidate_complete_aligned_occurrences"] - removed == c["fresh_globally_single_candidate_occurrences"]
    assert c["reconstructed_E243_selected_cases"] == 0
    assert compute["generated_only"] and compute["native_prose_or_old_scores_opened"] is False
    assert compute["gate"]["generated_admitted"] and compute["gate"]["peak_allocator_bytes"] <= 8 * 2**30
    assert set(compute["gate"]["by_arm"]) == {"identity", "key-first", "key-all"}
    print(json.dumps({"qualified_source": True, "held_window_count": 256, "globally_excluded": removed,
                      "generated_timing_gate_passed": True}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

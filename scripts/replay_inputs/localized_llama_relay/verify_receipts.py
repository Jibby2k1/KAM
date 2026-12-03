"""Verify the public E623 receipt identities and the reported result."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
GRADE = "18e91c7162d556434b010439afaa4eb7e0972d6c449a1fddc7986d790427411d"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(stem):
    return json.loads((HERE / f"receipts/{stem}.safe.json").read_text())


def verify():
    for line in (HERE / "RESULT.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        assert digest(HERE / name) == expected
    assert digest(HERE / "receipts/assessment-grade.safe.json") == GRADE
    commission = read("commissioning-grade")
    assessment = read("assessment-grade")
    for grade, stem in ((commission, "commission"), (assessment, "assessment")):
        technical = read(f"{stem}-technical")
        score = read(f"{stem}-score")
        assert grade["technical_sha256"] == digest(HERE / f"receipts/{stem}-technical.safe.json")
        assert grade["score_sha256"] == digest(HERE / f"receipts/{stem}-score.safe.json")
        assert grade["families"] == technical["families"] == score["families"]
        assert grade["technical_pass"] and grade["keys_stayed_local"]
        assert not grade["row_scores_or_targets_emitted"]
    assert commission["stock_strict_all_four"] == 64
    assert assessment["eligible_dose_rows_per_sham"] == 9216
    assert assessment["zero_dose_row_hosts"] == 0
    assert len(assessment["arms"]) == 26
    assert len(assessment["registered_one_sided_bounds"]) == 76
    assert assessment["bootstrap"]["draws"] == 65536
    for mask in ("no-cut", "direct-cue-cut"):
        stock = assessment["arms"][f"{mask}:empty:baseline"]
        assert stock["strict_all_four"] == 128 and stock["full_vocab_exact_all_four"] == 0
    point = assessment["descriptive_paired_estimates"]
    full = point["no-cut:ABC:active:M"]["mean_logits"]
    isolated = point["no-cut:B:active:M"]["mean_logits"]
    complement = point["no-cut:AC:active:M"]["mean_logits"]
    direct = point["direct-cue-cut:ABC:active:M"]["mean_logits"]
    assert tuple(round(value, 3) for value in (full, isolated, complement, direct)) == (
        5.713, 5.398, 0.138, 11.995)
    lower = assessment["registered_one_sided_bounds"]
    modifier = lower["full-direct-cut-minus-no-cut"]
    assert modifier["mean_logits"] == direct - full
    assert round(modifier["one_sided_lower_familywise_logits"], 3) == 6.051
    assert assessment["decision"]["localized_six_row_bands"] == ["B"]
    assert assessment["decision"]["full_postquery_direct_mask_modifier_pass"]
    assert not assessment["decision"]["sham_specific_nonadditive_interactions"]
    for label in ("isolated", "complement"):
        for sign in ("+1", "-1"):
            assert lower[f"equivalence-B-{label}-{sign}"]["one_sided_lower_familywise_logits"] > 0


if __name__ == "__main__":
    verify()
    print("All six receipts and the localized relay decision verified.")

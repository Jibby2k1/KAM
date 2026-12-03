"""Check public numerical gate decisions against the frozen E610 aggregate receipts."""
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent/"receipts"
PINS = {
    "commissioning-grade": "7cd157d0066f83452a091c3d2b5b23c505c43a7631a563a315b73cafa15892e4",
    "assessment-grade": "19ebae2ef7d0fbef91115e923e15f586918728bd3527ef8f30efc537d389eda5",
    "assessment-technical": "fdf126df42de1e8377e677517f5767754e537c55558ef442c4319d1469efc08f",
    "assessment-score": "14edf6d910772185ce7d7c834b62bb89d046df98c7ae7d3d9171c01f0d5a6c6f",
}


def require(condition):
    if not condition:
        raise ValueError("E610 public provenance or decision arithmetic mismatch")


def read(name):
    raw = (HERE/(name+".safe.json")).read_bytes()
    require(0 < len(raw) <= 32_768 and sha256(raw).hexdigest() == PINS[name])
    return json.loads(raw)


def verify():
    commissioning, assessment, technical, score = map(read, PINS)
    require(commissioning["role"] == "commissioning" and commissioning["families"] == 64)
    require(commissioning["strict_all_four"] >= commissioning["floor"] == 48 and commissioning["pass"])
    require(assessment["role"] == "assessment" and assessment["families"] == 128 and assessment["views"] == 512)
    require(assessment["commissioning_grade_sha256"] == PINS["commissioning-grade"])
    require(assessment["technical_sha256"] == score["technical_sha256"] == PINS["assessment-technical"])
    require(assessment["score_sha256"] == PINS["assessment-score"] and assessment["compact_sha256"] == score["compact"]["sha256"])
    require(technical["status"] == "technical-pass" and technical["both_mask_earlier_bit_parity_views"] == 512)
    require(assessment["matched_rows_per_sham"] == 28_160 and assessment["keys_stayed_local"])
    must = assessment["decision"]
    competence = assessment["arms"]["no-cut:baseline:none"]["strict_all_four"] >= must["no_cut_stock_floor"] == 96
    require(competence == must["no_cut_stock_pass"])
    for mask, group in assessment["endpoints"].items():
        main = group["whole-earlier"]
        bounds = [
            x["one_sided_lower_familywise_logits"]
            for category in ("active_by_query", "active_minus_sham")
            for x in main[category].values()
        ]
        decision = competence and main["interchange"]["active"]["mean_logits"] >= 1 and min(bounds) > 0
        result = "whole_no_cut_group_effect_pass" if mask == "no-cut" else "whole_direct_cut_group_effect_pass"
        require(decision == must[result])
    modifier = assessment["mask_modifier"]
    means = [
        assessment["endpoints"][m]["whole-earlier"]["interchange"]["active"]["mean_logits"]
        for m in ("direct-cue-cut", "no-cut")
    ]
    require(abs(means[0]-means[1]-modifier["mean_logits"]) <= 1e-14)
    require((competence and must["whole_direct_cut_group_effect_pass"] and modifier["mean_logits"] >= 1
             and modifier["one_sided_lower_familywise_logits"] > 0) == must["increased_effect_under_direct_cut_pass"])
    return must


if __name__ == "__main__":
    print(json.dumps(verify(),sort_keys=True))

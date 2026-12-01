"""Check aggregate-only FewRel two-view decisions and reproducibility pins."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = HERE / "receipts"


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    for stated in (HERE / "SHA256SUMS").read_text().splitlines():
        value,name = stated.split("  ",1)
        assert digest(HERE / name) == value
    inputs = load(PIN / "input-seal.json")
    timing = load(PIN / "timing-input-seal.json")
    cal = load(PIN / "calibration-seal.json")
    protocol = load(HERE / "protocol.json")
    assert inputs["protocol_sha256"] == digest(HERE / "protocol.json")
    assert inputs["code_sha256"] == digest(HERE / "policy.py")
    assert timing["design_sha256"] == digest(HERE / "timing-protocol.json")
    assert timing["code_sha256"] == digest(HERE / "timing.py")
    assert timing["comparison_input_seal_sha256"] == digest(PIN / "input-seal.json")
    assert timing["exclude_total"] == 160 + 96 + 288
    assert timing["family_counts"] == {f:12 for f in protocol["families"]}
    assert cal["input_seal_sha256"] == digest(PIN / "input-seal.json") and not cal["gold_opened"]
    score = load(PIN / "comparison-aggregate.json")
    assert score["inputs"]["input-seal.json"] == digest(PIN / "input-seal.json")
    assert score["inputs"]["calibration-seal.json"] == digest(PIN / "calibration-seal.json")
    assert score["inputs"]["score-seal-calibration.json"] == cal["calibration_scores_sha256"]
    assert score["thresholds"] == cal["thresholds"] and not score["adaptive_end_to_end_timed"]
    nsources, npairs = 576,288
    counts = score["test"]
    assert set(counts) == set(protocol["families"])
    for family, values in counts.items():
        assert cal["thresholds"][family]["calibration_pairs"] == 32
        assert values["pairs"] == 96 and values["source_count"] == 192
        assert values["exact_answer_logit_bit_denominator"] == 1536
        assert 0<=values["exact_answer_logit_bits"]<=1536
        assert values["reference_source_disagreement"] == 0
        assert values["accepted_source_disagreement"] <= values["adaptive_source_disagreement"]
    ref = score["reference"]
    assert ref["pairs"] == npairs
    assert ref["correct_pairs"] == sum(v["pair_em_correct"]["reference"] for v in counts.values())
    assert isclose(ref["pair_em"],ref["correct_pairs"]/npairs)
    for name, value in score["comparisons"].items():
        assert value["correct_pairs"] == sum(v["pair_em_correct"][name] for v in counts.values())
        assert isclose(value["pair_em"],value["correct_pairs"]/npairs)
        assert isclose(value["gap_vs_full"],(value["correct_pairs"]-ref["correct_pairs"])/npairs,abs_tol=1e-12)
        disagree = sum(v[name+"_source_disagreement"] for v in counts.values())
        assert isclose(value["reference_source_decision_parity"],1-disagree/nsources)
        assert value["paired_interval"][0] <= value["paired_interval"][1]
        if name == "fixed_two":
            g=protocol["fixed_two_gate"]
            assert value["passes"] == (value["paired_interval"][0] >= g["paired_lower_bound_min"])
        elif name == "adaptive":
            g=protocol["adaptive_gate"]
            assert isclose(value["view_savings"],sum(v["accepted_sources"] for v in counts.values())/(2*nsources))
            assert value["passes"] == (value["paired_interval"][0] >=g["paired_lower_bound_min"]
                         and value["reference_source_decision_parity"]>=g["reference_source_decision_parity_min"]
                         and value["view_savings"]>=g["view_savings_min"])
    timed = load(PIN / "timing-aggregate.json")
    assert timed["comparison_aggregate_sha256"] == digest(PIN / "comparison-aggregate.json")
    assert timed["input_seal_sha256"] == digest(PIN / "timing-input-seal.json")
    eligible = ["reference"] + [name for name in ("fixed_two","adaptive") if score["comparisons"][name]["passes"]]
    assert timed["routes"] == eligible and timed["was_timed"] == (len(eligible)>1)
    if timed["was_timed"]:
        assert timed["timed_source_repeats"]==180 and set(timed["per_route"])==set(eligible)
    print("Verified independent 96-pair calibration, 288-pair test, retained scores and timing eligibility.")


if __name__=="__main__":
    main()

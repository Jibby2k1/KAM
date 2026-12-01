"""Verify the E177 publication, arithmetic and frozen decisions using aggregate receipts."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def receipt(name):
    return json.loads((ROOT / "receipts" / name).read_bytes())


def match(a, b):
    assert isclose(a, b, rel_tol=0, abs_tol=2e-12), (a, b)


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, rel = line.split("  ", 1)
        assert digest(ROOT / rel) == h, rel
    scored = receipt("aggregate.json")
    sealed = receipt("score-seal.json")
    done = receipt("terminal.json")
    admitted = receipt("timing-admission.json")
    source = json.loads((ROOT / "source" / "source-receipt.json").read_bytes())
    protocol = json.loads((ROOT / "source" / "protocol.json").read_bytes())
    assert done["status"] == "sealed-complete" and done["held_wire_opened"]
    assert digest(ROOT / "receipts" / "score-seal.json") == done["score_seal_sha256"] == scored["score_seal_sha256"]
    assert digest(ROOT / "receipts" / "timing-admission.json") == sealed["timing_admission_sha256"]
    assert digest(ROOT / "gpu" / "plan.json") == sealed["plan_sha256"]
    assert digest(ROOT / "gpu" / "grade_v2.py") == scored["grader_sha256"]
    assert digest(ROOT / "source" / "source-receipt.json") == sealed["source_receipt_sha256"] == scored["source_receipt_sha256"]
    assert scored["rows"] == scored["groups"] == source["rows"] == 384
    assert scored["target_tokens"] == source["target_tokens"] == 480
    assert scored["aggregate_only"] and sealed["held_wire_opened_only_after_preflight"]
    assert sealed["private_roles_unavailable_during_scoring"] and admitted["go"]
    assert scored["four_arms_share_original_position_tokens_targets"]
    assert source["normalized_overlap_E164_rows"] == source["normalized_overlap_E171_rows"] == 0
    assert len(sealed["raw_score_sha256"]) == len(admitted["checkpoints"]) == len(scored["scores_per_checkpoint_arm"]) == 7
    for data in admitted["checkpoints"].values():
        checked = data["generated"]
        assert checked["all_branches_finite"] and checked["scalar_key_mask_and_target_geometry"]
        assert all(branch["exact_pad_and_future_gold_isolation"] for branch in checked["branches"].values())
        assert all(checked["branches"][m]["restored_key_positive_and_local_bit_exact"] for m in ("keep_a", "keep_b"))
    base = scored["scores_per_checkpoint_arm"]["0-untouched-pretrained"]
    groups = {"untouched": ({m:v["all"] for m,v in base.items()}, scored["untouched_within_source_distal_effects"])}
    for arm, data in scored["paired_seed_means"].items():
        groups[arm] = data, scored["adapter_within_policy_distal_effects"][arm]
    for arm, (rows, deltas) in groups.items():
        assert set(rows) == {"full", "local", "sham", "target"}
        loss = {k:v["word_nll"] for k,v in rows.items()}
        d = loss["local"] - loss["full"]
        for variant, metric in (("target", "word_nll_recovered_fraction"), ("sham", "word_nll_sham_recovered_fraction")):
            r = deltas[metric]
            if d:
                match(r["unclipped_observed_fraction"], (loss["local"] - loss[variant]) / d)
            if r["effect"] is not None:
                assert r["conditional_95"] is not None and not r["nonpositive_bootstrap_denominators"]
                match(r["effect"], r["unclipped_observed_fraction"])
        for operation, a, b in (("local_minus_full", "local", "full"), ("local_minus_target", "local", "target"),
                                 ("sham_minus_target", "sham", "target"), ("local_minus_sham", "local", "sham"),
                                 ("target_minus_full", "target", "full")):
            match(deltas[f"{operation}_word_nll"]["effect"], loss[a] - loss[b])
            match(deltas[f"{operation}_word_accuracy"]["effect"], rows[a]["greedy_word_accuracy"] - rows[b]["greedy_word_accuracy"])
    for name, row in scored["kam_minus_dot_interaction"].items():
        match(row["effect"], groups["kam"][1][name]["effect"] - groups["dot"][1][name]["effect"])
    gates = protocol["untouched_primary_gates"]
    u = groups["untouched"][1]
    expected = {"untouched_competence": groups["untouched"][0]["full"]["greedy_word_accuracy"] >= gates["intact_accuracy_floor"]}
    for gate, metric, requirement in (
        ("long_context_gap", "local_minus_full_word_nll", "local_minus_full_word_nll_minimum"),
        ("target_gain", "local_minus_target_word_nll", "local_minus_target_word_nll_minimum"),
        ("target_specificity", "sham_minus_target_word_nll", "sham_minus_target_word_nll_minimum"),
        ("recovered_fraction", "word_nll_recovered_fraction", "fraction_of_full_gap_recovered_minimum"),
    ):
        cell = u[metric]
        expected[gate] = cell["effect"] is not None and cell["effect"] >= gates[requirement] and cell["conditional_95"][0] > 0
    expected["distal_addback_passes"] = all(expected.values())
    assert expected == scored["prespecified_decisions"]
    print("Verified sealed scores, all seven checkpoint receipts, paired arithmetic and frozen gates across 384 passages.")


if __name__ == "__main__":
    verify()

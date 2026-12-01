"""Independent aggregate-only receipt and rational-policy checks for E159."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import isclose
from pathlib import Path
import json


HERE = Path(__file__).resolve().parent
AGG = "6d0c55792b236883740d065d4b3c9bfdfb321f808698651432d3e9999044a48e"
LOCK = "1ae39b6a6f92fa351d2b175fafe08e63b8b117b2afc7d1732fa63cdf93e61c4e"
NAMES = {"aggregate.json", "execution-lock.json", "protocol.json", "PROTOCOL.md", "source-authentication.json",
         "split-seal.json", "prediction-seal.json", "diagnose.py", "README.md", "RECURRENCE.md",
         "verify_public.py", "SHA256SUMS"}
POLICIES = {"raw_first", "corrected_single", "selective", "pooled_reference"}
BASE = "0-untouched-pretrained"
TAGS = (BASE, *(f"{s}-lower_lr_kl05-{a}" for s in (731201,731211,731221) for a in ("kam","dot")))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(name):
    return sha256((HERE / name).read_bytes()).hexdigest()


def load(name):
    return json.loads((HERE / name).read_bytes())


def exact_model_amounts():
    for name in ("source-authentication.json", "split-seal.json", "prediction-seal.json"):
        check(not any(isinstance(v,list) for v in load(name).values()), "Unexpected unaggregated rows")
    lock, cfg, out, auth, split, predictions = map(load, ("execution-lock.json","protocol.json","aggregate.json",
                       "source-authentication.json","split-seal.json","prediction-seal.json"))
    check(lock["frozen_before_individual_score_or_gold_access"] and all(
          digest(k) == v for k,v in lock["source_sha256"].items()), "Wrong pre-data code lock")
    check(digest("aggregate.json") == AGG and digest("execution-lock.json") == LOCK and
          out["execution_lock_sha256"] == LOCK and out["source_job"] == 53724679, "Wrong aggregate or lock")
    check(auth["terminal_sha256"] == out["source_terminal_sha256"] == cfg["terminal_sha256"] and
          len(auth["seven_output_sha256"]) == 7 and not auth["individual_model_rows_opened"] and
          not auth["gold_opened"], "Seven-run provenance not sealed")
    check(predictions["source_authentication_sha256"] == digest("source-authentication.json") and
          predictions["split_seal_sha256"] == out["split_sha256"] == digest("split-seal.json") and
          out["prediction_seal_sha256"] == digest("prediction-seal.json"), "Custody receipts diverged")
    check(split["phase_component_counts"] == out["split_component_counts"] ==
          {"fit":64,"calibration":64,"held":164} and split["phase_claim_counts"] ==
          out["split_claim_counts"] == {"fit":386,"calibration":444,"held":1167} and
          not split["label_field_exported"] and not split["any_model_individual_rows_accessed_before_split"] and
          predictions["policy_frozen_before_constructing_held_decisions"] and
          not predictions["prediction_process_opened_gold"] and
          not predictions["fit_or_calibration_uses_gold"], "Unexpected split or label custody")
    check(out["historical_claims"] == 1997 and out["calibration_component_rank"] == 62 and
          out["view_count_only_no_hardware_latency"] and out["gold_joined_after_label_free_policies_and_predictions_were_sealed"],
          "Outcome scope mismatch")
    check(set(out["by_checkpoint"]) == set(TAGS), "Wrong checkpoint roster")
    for tag, model in out["by_checkpoint"].items():
        check(set(model["policies"]) == POLICIES and model["component_rank"] == 62 and
              0 <= model["calibration_components_exceeding_threshold"] <= 2, "Wrong calibrated policy")
        for name, row in model["policies"].items():
            check(row["n"] == 1167 and row["entailed_n"] == 581 and row["refuted_n"] == 586 and
                  row["exact"] == row["entailed_exact"] + row["refuted_exact"] and
                  row["fraction_all_views_saved"] == row["one_view"]/(2*row["n"]), "Counts or denominators differ")
            if name == "pooled_reference":
                check(row["one_view"] == row["decision_or_tie_disagreements"] == 0, "Reference changed")
            if name in ("raw_first","corrected_single"):
                check(row["one_view"] == 1167, "Always-single coverage changed")
        p = model["policies"]["selective"]
        summary = out["conditional_policies"][tag]["selective"]
        diff = (p["exact"]-model["policies"]["pooled_reference"]["exact"])/1167
        check(summary["one_view_rate"] == p["one_view"]/1167 and
              summary["decision_or_tie_disagreement"] == p["decision_or_tie_disagreements"]/1167 and
              summary["accuracy_delta_from_pooled"] == diff and
              summary["one_view_rate"] < .4 and summary["decision_or_tie_disagreement"] <= .005 and
              min(diff,summary["conditional_accuracy_delta_95"][0]) >= -.01 and
              not summary["practical_selective_gate"], "Assignment should miss coverage only")
    scope = {"0-untouched-pretrained": (8,691,692,1), "kam_three_seeds": (113,2198,2199,1),
             "dot_three_seeds": (318,2245,2244,1)}
    for family, title in (([BASE],BASE),(list(TAGS[1::2]),"kam_three_seeds"),
                          (list(TAGS[2::2]),"dot_three_seeds")):
        rows = [out["by_checkpoint"][m]["policies"] for m in family]
        singles = sum(r["selective"]["one_view"] for r in rows)
        exact = sum(r["selective"]["exact"] for r in rows)
        original = sum(r["pooled_reference"]["exact"] for r in rows)
        disagree = sum(r["selective"]["decision_or_tie_disagreements"] for r in rows)
        check((singles,exact,original,disagree) == scope[title], "Architecture arithmetic differs")
        p = out["conditional_policies"][title]["selective"]
        check(isclose(p["one_view_rate"],singles/(1167*len(rows))) and
              isclose(p["accuracy_delta_from_pooled"],(exact-original)/(1167*len(rows))) and
              not p["practical_selective_gate"], "Conditional gate differs from fixed counts")


def tiny_exact_policy():
    outcomes = 0
    numbers = tuple(Fraction(i,2) for i in range(-6,7))
    for first,mean,threshold in product(numbers, numbers, numbers[6:]):
        accepted = abs(first) > threshold
        if accepted and abs(first-mean) <= threshold:
            same_direction = 0 < min(first,mean) or max(first,mean) < 0
            check(same_direction, "Admitted exact error bound permits sign or tie flip")
        if abs(first) == threshold:
            check(not accepted, "Boundary must fall back")
        outcomes += 1
    maxima = [Fraction(x,8) for x in range(64)]
    maxima[0] = maxima[61]
    t = sorted(maxima)[61]
    check(sum(x>t for x in maxima) <= 2, "Wrong finite strict upper tail")
    n = 4
    acceptance = [True,False,False,True]
    views = sum(1 if accepted else 2 for accepted in acceptance)
    check(Fraction(2*n-views,2*n) == Fraction(sum(acceptance),2*n) == Fraction(1,4),
          "Savings recurrence failed")
    return outcomes


if __name__ == "__main__":
    check({p.name for p in HERE.iterdir()} == NAMES, "Unexpected package file or raw input")
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        pin, name = line.split(None,1)
        check(digest(name) == pin, "Wrong public checksum")
    exact_model_amounts()
    print(f"Exact E159 receipt, source commitments, and {tiny_exact_policy():,} independent rational cells passed.")

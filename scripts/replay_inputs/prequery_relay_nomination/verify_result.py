"""Check the public E592 aggregate and independently replay exact summary arithmetic."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
RECEIPT_SHA = "f028c3f65f0723b7b94b90f6c99f4165fdbeb0f01f060acf2fb91d22a5c09122"
STAGE_SHA = "3f7f284486b1d1dc0b4554f76e7c25e8799391c86e4cc86f55282bdf54136be2"
PROTOCOL_SHA = "d2c5ab3d6bc7c98bbf73d31d59dfc5e2374f4f5e5e8536725f96b63785505ed7"
SITE_ROSTER = tuple(product((8, 16, 24), (23, 26, 32, 38)))
SHAMS = ("global-signed", "block")
QUERIES = ("factual", "wrong-drawer")


def require(valid, check):
    if not valid:
        raise ValueError(check)


def mean(record):
    value = Fraction(record["mean_exact"])
    require(value == Fraction(record["mean_logits"]), "canonical_exact_dyadic_mean")
    return value


def mean_and_query(record):
    pooled = mean(record)
    query = [mean(record["by_query"][name]) for name in QUERIES]
    require(pooled == sum(query)/2, "equal_query_weight")
    return pooled, query


def output():
    raw = (HERE/"nomination.safe.json").read_bytes()
    require(sha256(raw).hexdigest() == RECEIPT_SHA, "exact_approved_original_aggregate")
    r = json.loads(raw)
    require(r["status"] == "nomination-grade-complete" and r["role"] == "nomination"
            and r["stage_sha256"] == STAGE_SHA and r["protocol_sha256"] == PROTOCOL_SHA
            and r["families"] == 64 and r["views"] == 256
            and r["all_compact_arrays_authenticated_before_owner_key"] is True
            and r["assessment_opened"] is r["raw_rows_emitted"] is False, "source_and_aggregate_guards")
    require(len(r["sites"]) == len(SITE_ROSTER) and set(r["sites"]) ==
            {f"layer-{layer:02}-row-{row:02}" for layer, row in SITE_ROSTER}, "all_registered_sites")
    decision = r["decision"]
    stock = r["stock"]
    require(stock["strict_all_four"] == decision["stock_all_four"] == 64 and stock["ties"] == 0
            and stock["full_vocab_exact_all_four"] == 0 and decision["stock_floor"] == 48
            and decision["stock_passed"] is True, "original_stock_competence")
    ranked = []
    gates_count = {k: 0 for k in ("above_both_shams", "actual_technical_geometry", "both_query_M_positive",
                                   "mean_M_at_least_one", "stock_at_least_48")}
    for tag, entry in r["sites"].items():
        layer, row = entry["site"]
        require(tag == f"layer-{layer:02}-row-{row:02}", "exact_coordinate_tag")
        t, s = entry["technical"], entry["scientific"]
        require(entry["disposition"] == "scored" and t["geometry_eligible"] is True
                and t["captured_donor_query_bit_pairs"] == 128 and t["complete_host_views"] == 256
                and t["matched_sham_views"] == dict.fromkeys(SHAMS, 256)
                and t["nonfinite_sham_views"] == dict.fromkeys(SHAMS, 0)
                and t["earlier_prefix_snapshot_row_matches"] == dict.fromkeys(("active", *SHAMS), 32*row*33)
                and re.fullmatch("[0-9a-f]{64}", t["sham_transform_sha256"]), "strict_technical_complete_aggregate")
        metrics = {arm: {effect: mean_and_query(s["arms"][arm][effect]) for effect in ("M","H","I")}
                   for arm in ("active", *SHAMS)}
        for arm in metrics:
            by_query = s["arms"][arm]["donor_follow"]
            require(by_query["strict_all_four"] == by_query["full_vocab_exact_all_four"] == 0,
                    "all_four_donor_preference_and_unrestricted")
            for q, m, h in zip(QUERIES, metrics[arm]["M"][1], metrics[arm]["H"][1], strict=True):
                require(m+h == 2*Fraction(stock["by_query"][q]["mean_goal_oriented_margin_logits"]),
                        "exact_donor_plus_host_equals_stock")
        mo, mq = metrics["active"]["M"]
        advantages = []
        for sham in SHAMS:
            a, aq = mean_and_query(s["active_minus_shams"][sham]["M_difference"])
            m_control, q_control = metrics[sham]["M"]
            require(a == mo-m_control and aq == [x-y for x,y in zip(mq,q_control,strict=True)],
                    "exact_active_minus_control")
            advantages.append(a)
        gates = {"above_both_shams": min(advantages)>0, "actual_technical_geometry": t["geometry_eligible"],
                 "both_query_M_positive": min(mq)>0, "mean_M_at_least_one": mo>=1, "stock_at_least_48": True}
        require(s["gates"] == gates and entry["selection_eligible"] == all(gates.values())
                and min(advantages) == Fraction(s["minimum_advantage_exact"])
                == Fraction(s["minimum_advantage_logits"]), "exact_registered_decision")
        for key,value in gates.items():
            gates_count[key] += value
        ranked.append((mo, layer, row, mq, advantages))
    value, layer, row, by_query, differences = max(ranked, key=lambda x:(x[0],-x[1],-x[2]))
    require(decision["status"] == "no-eligible-site" and decision["eligible_site_count"] == 0
            and all(decision[u] is None for u in ("selected_site", "selected_site_tag", "minimum_advantage_exact",
                                                 "minimum_advantage_logits"))
            and gates_count["mean_M_at_least_one"] == 0, "no_original_nomination")
    return {"receipt_sha256": RECEIPT_SHA, "independent_aggregate_check_passed": True,
            "nomination_eligible_sites": 0, "technical_sites": len(ranked), "strict_stock_all_four": 64,
            "stock_floor": 48, "family_denominator": 64, "view_denominator": 256,
            "stock_unrestricted_exact_all_four": 0, "any_arm_site_strict_donor_all_four_nonzero": False,
            "gates_passed_by_site": gates_count,
            "maximum_pooled_M_site_zero_indexed": [layer,row], "maximum_pooled_M_exact": str(value),
            "M_range_exact": [str(min(x[0] for x in ranked)),str(value)],
            "maximum_site_by_query_M_exact": {name: str(m) for name,m in zip(QUERIES,by_query,strict=True)},
            "maximum_site_control_advantage_M_exact": {n: str(m) for n,m in zip(SHAMS,differences,strict=True)},
            "assessment_opened": False, "no_rows_emitted": True}


if __name__ == "__main__":
    print(json.dumps(output(), sort_keys=True, separators=(",",":")))

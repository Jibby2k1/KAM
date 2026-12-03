"""Independent safe-only validation of the E611 release schema and count arithmetic."""

from argparse import ArgumentParser
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


ARM_NAMES=("zero","ordinary","directional")
THRESHOLDS=tuple(f"2^-{j}" for j in (16,14,12,10,8,6))
SCOPE_NAMES=("unconditional","both_endpoints_eligible_by_support_arity","all_three_arms_common_complete")


def require(x):
    if not x:
        raise ValueError("e611-inconsistent-aggregate")


def integers(x):
    require(all(type(a) is int and a>=0 for a in x))


def frame_check(doc,exact=None):
    scale_map=doc["scores_by_common_factor"]
    base=scale_map["1"]["arms"]
    seen={}
    n,p=doc["endpoints"],doc["pairs"]
    require(n==2*p and doc["arms"]==list(ARM_NAMES) and doc["k"]==5 and doc["decimal_precision_digits"]==63)
    for scale,frame in scale_map.items():
        require(scale in {"1","0.5","2"} and set(frame["arms"])==set(ARM_NAMES))
        for arm,r in frame["arms"].items():
            require(r["unconditional"]["endpoint_denominator"]==n and r["unconditional"]["pair_denominator"]==p)
            for name in SCOPE_NAMES:
                v=r[name]
                den={"endpoints":v["endpoint_denominator"],"pairs":v["pair_denominator"]}
                require(v["counts"]==base[arm][name]["counts"])
                require(den["endpoints"]>=2*den["pairs"])
                if name=="both_endpoints_eligible_by_support_arity":
                    require(den["endpoints"]==2*den["pairs"])
                if name=="all_three_arms_common_complete":
                    require(den==v["counts"]["complete_at_five"])
                if (scale,name) in seen:
                    require(seen[scale,name]==den)
                else:
                    seen[scale,name]=den
                for unit in den:
                    all_n=den[unit]
                    integers((all_n,))
                    complete=v["counts"]["complete_at_five"][unit]
                    pos=v["counts"]["positive_radius_complete_at_five"][unit]
                    zero=v["counts"]["complete_with_zero_radius_cutoff_tie"][unit]
                    require(pos<=complete<=all_n and zero<=all_n)
                    if unit=="endpoints":
                        require(pos+zero==complete)
                    previous=(pos,pos)
                    for h in THRESHOLDS:
                        q=v["robustness_curve"][h][unit]
                        lo,hi=q["certified_robust"],q["possible_robust"]
                        integers((lo,hi,q["numerically_unresolved"],q["certified_not_strictly_robust"]))
                        require(lo<=hi<=pos and lo<=previous[0] and hi<=previous[1] and hi-lo==q["numerically_unresolved"]
                                and all_n-hi==q["certified_not_strictly_robust"])
                        previous=(lo,hi)
            for metric in (*r["pool_and_gap_diagnostics"]["positive_author_target_gap_bins"].values(),
                            r["pool_and_gap_diagnostics"]["resolved_positive_bottleneck_endpoints"]):
                if metric is None:
                    continue
                require(type(metric["count"]) is int and metric["count"]>0)
                for field in ("radius_mean_enclosure_nats","affected_mass_mean_enclosure","within_pool_KL_mean_enclosure"):
                    lo,hi=map(Decimal,metric[field])
                    require(lo.is_finite() and hi.is_finite() and 0<=lo<=hi)
                require(Fraction(metric["gap_mean_exact_binary64_rational"])>0)
    boot=scale_map["1"]["paired_unconditional"]
    require(boot["draws"]==8192 and boot["seed"]==611093 and boot["all_arms_use_identical_draws"] is True)
    for h in THRESHOLDS:
        for comparator in ("zero","ordinary"):
            for unit,total in (("endpoints",n),("pairs",p)):
                value=boot["statistics"][h][comparator][unit]
                a=base["directional"]["unconditional"]["robustness_curve"][h][unit]
                b=base[comparator]["unconditional"]["robustness_curve"][h][unit]
                want=(Fraction(a["certified_robust"]-b["possible_robust"],total),
                      Fraction(a["possible_robust"]-b["certified_robust"],total))
                require(tuple(map(Fraction,value["observed_mean_interval_rational"]))==want)
                lo,hi=map(Fraction,value["paired_equal_tail_95_envelope_rational"])
                require(-1<=lo<=hi<=1 and value["paired_equal_tail_95_envelope"]==[float(lo),float(hi)])
    if exact is not None:
        require((n,p,doc["candidate_occurrences"])==exact and set(scale_map)=={"1","0.5","2"})
    return {"aggregate_checks_pass":True,"endpoints":n,"pairs":p,"arms":len(ARM_NAMES),
            "fixed_kl_thresholds":len(THRESHOLDS),"all_paired_point_range_identities":True}


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("safe",type=Path)
    ap.add_argument("--sha256",required=True)
    opt=ap.parse_args()
    raw=opt.safe.read_bytes()
    require(sha256(raw).hexdigest()==opt.sha256)
    obj=json.loads(raw)
    parents={
        "e581_stage_sha256":"e9705d9ff444a83ec85cad1c187d897993b8a12ca719d07920d46764da770be9",
        "e581_grade_sha256":"7dfdbd16f8ca4f8eecbb862a6117ffc150380022715f047821b52a466724f740",
        "e580_rank_sha256":"39e92c77bb12bf59cb176fc31b6d24dcc3973b54d5c3066db1474984b4081e53",
        "e572_handoff_sha256":"5b34e3a733268c9bab25b3b105031fbae40f22abb68cf8c7bf8a27a7c80004dd",
        "e583_source_stage_sha256":"8bef006653e2b97ad88b5dae8be935e039030be5a343265fefd87a52a277de09",
    }
    require(obj["study"]=="kam-e611-conditionalqa-forward-kl-radius-v1"
            and obj["status"]=="complete_exact_interval_diagnostic"
            and {k:obj[k] for k in parents}==parents
            and obj["implementation_lock_sha256"]=="f114066abf656abfc10048c52a6a47d84022d1e82271e2e92672ad1807b12cc7"
            and obj["prospective_sha256"]=="74f12034ed7f10e3ade1d00694c03964896117a5d215f40edce94025e67d3017")
    require(obj["raw_rows_or_labels_emitted"] is False and obj["complete_score_authentication_before_owner_key"] is True
            and obj["archived_completion_reproduced_exactly"] is True)
    print(json.dumps(frame_check(obj,(802,401,81558)),sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()

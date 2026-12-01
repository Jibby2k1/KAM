"""Verify matched fit lineage, independent rival choice and aggregate decisions."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json


HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def close(lhs,rhs):
    assert abs(lhs-rhs) <= 1e-14, (lhs,rhs)


def gates(plan, result):
    cfg = plan["decision"]
    def signal(x,min_seeds=4):
        return x["mean"]>=cfg["minimum_gap"] and x["paired_95pct"][0]>0 and x["positive_seeds"]>=min_seeds
    m = result["arms"]
    c = result["contrasts"]
    capable = {arm:x["known_accuracy"]["mean"]>=cfg["minimum_known_accuracy"] and
               signal(x["known_requested_minus_wrong"],0) for arm,x in m.items()}
    assert capable == result["known_competence"]
    direct = all(capable[k] for k in capable if k.startswith("direct")) and all(
        signal(c[k]) for k in ("direct_later_low","direct_later_high"))
    neutral = all(capable[k] for k in capable if k.startswith("neutral")) and all(
        signal(c[k]) for k in ("neutral_later_low","neutral_later_high"))
    all_cap = all(capable.values())
    radius = cfg["equivalence_radius"]
    limits = c["neutral_order"]["paired_95pct"]
    gate = {"four_arm_competence":all_cap,"direct_order_switch":direct,"neutral_order_switch":neutral,
            "readout_position":all_cap and direct and -radius<=limits[0]<=limits[1]<=radius
                                  and signal(c["readout_order_interaction"]),
            "recency_neutral":all_cap and direct and neutral,
            "low_digit_identity":all_cap and all(signal(x["low_minus_high"]) for x in m.values())}
    assert gate == result["registered"]
    expected = [name for name in ("readout_position","recency_neutral","low_digit_identity") if gate[name]]
    assert result["status"] == (expected if expected else ["unresolved"])


def profiles_and_arithmetic(plan, seal, pre, post, choices, result):
    k,n = seal["known_lags"],seal["novel_lags"]
    lags = set(k+n)
    assert lags == set(range(4,36)) and len(k)==24 and len(n)==8
    assert set(pre) == set(post) == set(choices)
    seed_count = len(plan["training"]["seeds"])
    per_seed = []
    for aidx,arm in enumerate(plan["arms"]):
        vals = []
        for sidx,seed in enumerate(plan["training"]["seeds"]):
            mid = f"{arm}-{seed}"
            current = post[mid]
            for lag in lags:
                c = choices[mid][str(lag)]
                eligible = {"wrong":lags-{lag}}
                if lag in n:
                    eligible.update(seal["rival_pools"][str(lag)])
                assert len(eligible["wrong"])==31
                for label,pool in eligible.items():
                    assert c[label] == sorted(pool,key=lambda d:(-pre[mid][lag-4][d-4],d))[0]
            def score(lag,role):
                d = lag if role=="req" else choices[mid][str(lag)][role]
                return current[lag-4][d-4]
            kr = mean(score(d,"req") for d in k)
            kw = mean(score(d,"wrong") for d in k)
            same_h = mean(score(d,"high") for d in n)
            same_l = mean(score(d,"low") for d in n)
            vals.append(same_l-same_h)
            recomputed = {"known_requested":kr,"known_wrong":kw,"known_requested_minus_wrong":kr-kw,
                          "novel_requested":mean(score(d,"req") for d in n),
                          "novel_wrong":mean(score(d,"wrong") for d in n),
                          "same_high":same_h,"same_low":same_l,"low_minus_high":same_l-same_h}
            for key,value in recomputed.items():
                close(value,result["arms"][arm][key]["per_seed"][sidx])
        per_seed.append(vals)
    for sidx,(dl,dh,nl,nh) in enumerate(zip(*per_seed,strict=True)):
        rec = {"direct_later_low":dl,"direct_later_high":-dh,"neutral_later_low":nl,"neutral_later_high":-nh,
               "direct_low_identity":(dl+dh)/2,"neutral_low_identity":(nl+nh)/2,
               "direct_order":(dl-dh)/2,"neutral_order":(nl-nh)/2,
               "readout_order_interaction":(dl-dh-nl+nh)/2}
        for key,value in rec.items():
            close(value,result["contrasts"][key]["per_seed"][sidx])
    groups = [*result["arms"].values(),result["contrasts"]]
    for group in groups:
        for v in group.values():
            assert len(v["per_seed"])==seed_count
            close(mean(v["per_seed"]),v["mean"])
            assert sum(x>0 for x in v["per_seed"])==v["positive_seeds"]
    assert len(pre)==len(plan["arms"])*seed_count
    return len(pre)*sum(1+2*(d in n) for d in lags)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    args=p.parse_args()
    plan=load(HERE/"design.json")
    local=args.work
    manifest=load(local/"manifest.json")
    locks=load(HERE/"execution-lock.json")
    assert locks["source"] == {name:sha(HERE/name) for name in locks["source"]}
    assert manifest["execution_sha256"]==sha(HERE/"execution-lock.json")
    assert all(x["whole_body_overlap"]==0 for x in manifest["arrays"].values())
    before, after = local/"calibration", local/"confirmation"
    handoff, settled = load(before/"selection.json"),load(after/"result.json")
    assert handoff["confirmation_scored"] is False
    assert handoff["fit_admission"]==settled["fit_admission"]
    assert len(settled["fit_admission"])==20
    assert handoff["manifest_sha256"]==settled["manifest_sha256"]==sha(local/"manifest.json")
    assert handoff["calibration_input_sha256"]==manifest["arrays"]["calibration"]["sha256"]
    assert settled["confirmation_input_sha256"]==manifest["arrays"]["confirmation"]["sha256"]
    assert handoff["profiles_sha256"]==sha(before/"lag-means.json")
    assert handoff["rivals_sha256"]==sha(before/"rivals.json")
    assert settled["profiles_sha256"]==sha(after/"lag-means.json")
    assert settled["selection_sha256"]==sha(before/"selection.json")
    for stage in (handoff,settled):
        t=stage["timing"]
        assert t["scoring_calls"]==5120 and t["token_visits"]==15728640
        assert t["compute_threads"]==t["interop_threads"]==1
    rows=profiles_and_arithmetic(plan,manifest,load(before/"lag-means.json"),load(after/"lag-means.json"),
                                 load(before/"rivals.json"),settled["result"])
    gates(plan,settled["result"])
    print(f"Verified {rows} calibration rivals, matched evidence subtraction, fit receipts and all registered decisions.")


if __name__=="__main__":
    main()

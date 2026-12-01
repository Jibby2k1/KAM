"""Audit aggregate neutral pilot commitments and optional scratch rival profiles."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

BASE=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def close(a,b):
    assert abs(a-b)<=1e-14,(a,b)


def audit_aggregate(root,protocol,locks,m,pre,post):
    assert isinstance(locks,dict) and set(locks)=={"pilot","E132"}
    assert all(digest(BASE/f)==sha for f,sha in locks["pilot"].items())
    man=digest(root/"manifest.json")
    assert m["execution_sha256"]==digest(BASE/"execution-lock.json")
    assert m["fit_steps"]==m["scoring_calls"]==0
    assert m["new_distinct_bodies"]==66048 and len(m["archives"])==4
    assert m["prior_distinct_body_reservations"]==269888
    assert len(m["resume_file_pins"])==len(m["prior_fit_admission"])==8
    for stage,key in ((pre,"calibration"),(post,"assessment")):
        assert stage["manifest_sha256"]==man
        assert stage["body_file_sha256"]==m["archives"][key]["sha256"]
        assert stage["scored_known_query_ids"]==m["known_lags"]
        assert stage["new_held_queries_rendered"] is False
        t=stage["timing"]
        assert t["calls"]==1536 and t["token_visits"]==4718592
        assert t["workers"]==t["interop_threads"]==1
        o=stage["cue_blind_oracle"]
        assert 0<o["right"]<=o["evaluated"]==256*24
    assert len(m["known_lags"])==24 and not set(m["known_lags"]) & {4,5,14,15,24,25,34,35}
    assert post["selection_sha256"]==digest(root/"calibration"/"receipt.json")
    assert pre["assessment_scored"] is False
    assert pre["fit_receipts"]==post["fit_receipts"] and len(post["fit_receipts"])==8
    q=post["population_cue_blind_oracle"]
    assert Fraction(q["numerator"],q["denominator"])==Fraction(139261564235898859637,590295810358705651712)
    close(q["value"],q["numerator"]/q["denominator"])
    result=post["result"]
    assert result["decision_scope"]=="known-code development only" and result["held_code_scoring_calls"]==0
    g=protocol["gates"]
    expected={}
    for arm,rows in result["estimates"].items():
        for key,stats in rows.items():
            for value in stats.values():
                assert len(value["seeds"])==2 and value["ci95"][0]<=value["ci95"][1]
                close(value["mean"],mean(value["seeds"]))
            for i in range(2):
                close(stats["margin"]["seeds"][i],stats["requested"]["seeds"][i]-stats["wrong"]["seeds"][i])
        for name,change in rows["change"].items():
            for i in range(2):
                close(change["seeds"][i],rows["final"][name]["seeds"][i]-rows["base"][name]["seeds"][i])
        final=rows["final"]
        expected[arm]=(min(final["accuracy"]["seeds"])>=g["minimum_exact_each_seed"] and
                       min(final["margin"]["seeds"])>=g["minimum_known_margin_each_seed"] and
                       final["margin"]["ci95"][0]>g["minimum_aggregate_lower_margin"])
    assert result["per_arm_go"]==expected and result["go"]==all(expected[a] for a in g["required_arms"])


def audit_profiles(root,protocol,m,pre,post):
    cal=root/"calibration"
    end=root/"assessment"
    for stage,receipt in ((cal,pre),(end,post)):
        assert digest(stage/"lag-means.json")==receipt["profile_sha256"]
    assert digest(cal/"rivals.json")==pre["rival_sha256"]
    calibration=load(cal/"lag-means.json")
    evaluated=load(end/"lag-means.json")
    rivals=load(cal/"rivals.json")
    known=m["known_lags"]
    assert len(calibration)==len(evaluated)==len(rivals)==16
    for k,prof in calibration.items():
        assert len(prof)==24 and all(len(line)==32 for line in prof)
        expected=[sorted(set(range(4,36))-{d},key=lambda x:(-row[x-4],x))[0]
                  for d,row in zip(known,prof,strict=True)]
        assert rivals[k]==expected
    for arm,v in post["result"]["estimates"].items():
        for phase,age in (("base",protocol["base_age"]),("final",protocol["final_age"])):
            for i,seed in enumerate(protocol["seeds"]):
                model=f"{arm}-{seed}:{age}"
                f=evaluated[model]
                req=mean(r[d-4] for d,r in zip(known,f,strict=True))
                wrong=mean(r[d-4] for d,r in zip(rivals[model],f,strict=True))
                close(req,v[phase]["requested"]["seeds"][i])
                close(wrong,v[phase]["wrong"]["seeds"][i])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--scratch-profiles",action="store_true")
    args=p.parse_args()
    root=args.work
    protocol=load(BASE/"protocol.json")
    locks=load(BASE/"execution-lock.json")
    m=load(root/"manifest.json")
    pre=load(root/"calibration"/"receipt.json")
    post=load(root/"assessment"/"receipt.json")
    audit_aggregate(root,protocol,locks,m,pre,post)
    if args.scratch_profiles:
        audit_profiles(root,protocol,m,pre,post)
        print("Verified all 384 calibrated rival choices and the per-seed aggregate couplings.")
    print("Verified known-only phase ledgers, matched readout and the registered competence decision.")


if __name__=="__main__":
    main()

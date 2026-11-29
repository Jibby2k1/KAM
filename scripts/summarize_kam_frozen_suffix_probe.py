#!/usr/bin/env python3
"""Verify matched held-out results from frozen-state sufficiency readouts."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_evidence_loss import read

PROTOCOL="kam-frozen-suffix-sufficiency-probe-v1"
BASE="abstain_token"
LEARNED="linear_hidden"
READERS=("protected","flash")
FIXTURES={
    "fit":"answer-abstention-fit",
    "exact":"candidate-free-deletion",
    "native":"native-generation",
}


def metrics(margins):
    p,n=margins[:,:,0],margins[:,:,1]
    a,b=p>0.,n<0.
    rank=(p>n)+.5*(p==n)
    return {"intact_accept":a,"incomplete_reject":b,
            "balanced_accuracy":(a.astype(float)+b)/2.,"joint":a&b,"paired_rank":rank,
            "score_margin":p-n}


def summarize(work):
    fixtures={k:work/name/"manifest.json" for k,name in FIXTURES.items()}
    specs={k:read(p) for k,p in fixtures.items()}
    hashes,outcomes,fit={}, {}, {}
    for domain in ("exact","native"):
        for field in ("id","family"):
            assert {r[field] for r in specs["fit"]["cases"]}.isdisjoint(r[field] for r in specs[domain]["cases"])
    for policy in READERS:
        outcomes[policy]={}
        arms={BASE:[],LEARNED:[]}
        for seed in SEEDS:
            path=work/f"frozen-suffix-probe-{seed}-{policy}.json"
            data=read(path)
            hashes[path.stem]=digest(path)
            assert (data["protocol"],data["seed"],data["reader"],data["width"],data["iterations"])==(
                PROTOCOL,seed,policy,8192,500)
            assert data["ridge_grid"]==[.001,.01,.1,1.]
            assert data["fixtures"]=={k:digest(p) for k,p in fixtures.items()}
            base=work/f"eval-{seed}-protected-evidence.json"
            assert data["core_eval_sha256"]==digest(base)
            assert data["adapter_sha256"]==read(base)["updated_adapter_sha256"]
            for name,result in data["results"].items():
                arms[name].append(result["scored"])
                fit[f"{seed}-{policy}-{name}"]={k:v for k,v in result.items() if k!="scored"}
        for label in ("exact","native"):
            cases=specs[label]["cases"]
            assert len(cases)==(60 if label=="exact" else 116)
            names=np.asarray([r["family"] for r in cases])
            expected=[r["id"] for r in cases]
            values={}
            for mode,raw in arms.items():
                panels=[r[label] for r in raw]
                assert all([q["id"] for q in r]==expected for r in panels)
                vec=np.asarray([[(c["present_score"],c["missing_score"]) for c in r] for r in panels])
                assert np.isfinite(vec).all()
                values[mode]=metrics(vec)
            masks={"all":np.ones(len(cases),dtype=bool)}
            if label=="exact":
                masks["clean"]=np.asarray([not r["same_witness_elsewhere"] for r in cases])
                assert masks["clean"].sum()==36
            else:
                masks["terminal_retained"]=np.asarray([not r["terminal_missing"] for r in cases])
            cohorts={}
            for cohort,selected in masks.items():
                base,head=({m:x[:,selected] for m,x in values[k].items()} for k in (BASE,LEARNED))
                output={k:{name:{"mean":float(v.mean()),"by_seed":v.mean(axis=1).tolist()}
                           for name,v in stat.items()} for k,stat in ((BASE,base),(LEARNED,head))}
                paired={k:continuous_interval(head[k].astype(float)-v,names[selected]) for k,v in base.items()}
                cohorts[cohort]={"count":int(selected.sum()),"arms":output,"matched_delta":paired}
            outcomes[policy][label]=cohorts
    signal=outcomes["protected"]["native"]["all"]["matched_delta"]["paired_rank"]
    passed=(signal["mean_delta"]>=.05 and signal["paired_family_bootstrap95_given_seeds"][0]>0.
            and sum(x>0. for x in signal["by_seed"])>=2)
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"outcomes":outcomes,
            "fit":fit,"native_rank_pass":passed}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))

#!/usr/bin/env python3
"""Select an inference threshold on disjoint data and replay fixed test decisions."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval
from prepare_kam_evidence_loss import read
from prepare_kam_native_generation import CALIBRATION, CHUNKS
from summarize_kam_answer_abstention_fit import GROUNDED, PORTIONS, receipts
from summarize_kam_candidate_free_deletion import metrics

PROTOCOL="kam-native-protected-abstention-threshold-v1"
THRESHOLDS=(-2.,0.,1.,2.,4.,6.,8.,10.)
ANSWER_ONLY="answer_only"


def scoring_rows(raw,threshold):
    decisions=[]
    for r in raw:
        if r["abstention_lead"]>=threshold:
            row={"answer_em":False,"answer_f1":r["canonical_f1"],"abstain_exact":True,
                 "abstain_relaxed":True,"generated_tokens":r["canonical_tokens"],"eos":True,"cap":False}
        else:
            row=r["alternate"]
        decisions.append(row)
    return metrics(decisions)


def diagnostic_ceilings(raw):
    """Describe the held-out ceiling without exporting any test-tuned threshold."""
    intact = raw[::2]
    incomplete = raw[1::2]
    assert len(intact) == len(incomplete) and len(intact) > 0
    assert all(a["id"] == b["id"] and a["status"] == "present" and b["status"] == "missing"
               for a, b in zip(intact, incomplete, strict=True))
    lower = np.asarray([row["abstention_lead"] for row in intact])
    upper = np.asarray([row["abstention_lead"] for row in incomplete])
    answers = np.asarray([row["alternate"]["answer_em"] for row in intact], dtype=bool)
    rejects = np.asarray([row["alternate"]["abstain_exact"] for row in incomplete], dtype=bool)
    observed = np.unique(np.concatenate((lower, upper)))
    above = np.nextafter(observed[-1], np.inf)
    assert np.isfinite(above)
    at = np.append(observed, above)[:, None]
    best_shared = (answers & (lower < at) & (rejects | (at <= upper))).mean(axis=1).max()
    per_pair = (answers & (rejects | (lower < upper))).mean()
    assert best_shared <= per_pair <= answers.mean()
    return {"alternate_answer_em": float(answers.mean()), "per_pair_threshold_joint": float(per_pair),
            "shared_threshold_joint": float(best_shared)}


def audit_evidence(work,manifest,phase,spans,keys,hashes,threshold=None,pin=None):
    cases=read(manifest)["cases"]
    expected=[(q["id"],label) for q in cases for label in ("present","missing")]
    output={}
    for seed in SEEDS:
        result=[]
        for shard,(first,last) in enumerate(spans):
            file=work/f"abstention-threshold-{phase}-{seed}-{GROUNDED}-{shard}.json"
            e=read(file)
            hashes[file.stem]=digest(file)
            key=keys[seed,GROUNDED]
            assert all(e[k]==v for k,v in key.items() if k!="protocol")
            assert e["fit_protocol"]==key["protocol"] and e["protocol"]==PROTOCOL
            assert (e["phase"],e["test_fixture_sha256"],e["shard"],e["reader"],e["threshold"])==(
                phase,digest(manifest),shard,"protected",threshold)
            if phase!="dev":
                assert e["calibration_sha256"]==pin
            assert e["results"]["exact_future_mutation_logits"]==513024
            found=e["results"]["records"]
            assert [(r["id"],r["status"]) for r in found]==expected[first:last]
            assert all(np.isfinite(r["abstention_lead"]) for r in found)
            result.extend(found)
        assert len(result)==len(expected)
        output[seed]=result
    return output


def calibrate(work):
    fixture=work/"answer-abstention-fit"/"manifest.json"
    dev=work/"abstention-calibration"/"manifest.json"
    keys,_,hashes=receipts(work,fixture)
    check=read(dev)
    assert check["protocol"]==CALIBRATION and len(check["cases"])==48
    assert check["fit_fixture_sha256"]==digest(fixture)
    for field in ("id","family"):
        assert {r[field] for r in check["cases"]}.isdisjoint(r[field] for r in read(fixture)["cases"])
    results=audit_evidence(work,dev,"dev",((0,96),),keys,hashes)
    scope={}
    for threshold in THRESHOLDS:
        rows=[scoring_rows(results[s],threshold) for s in SEEDS]
        scope[str(threshold)]={key:float(np.stack([r[key] for r in rows]).mean()) for key in rows[0]}
    chosen=max(THRESHOLDS,key=lambda v:(scope[str(v)]["pair_correct"],scope[str(v)]["answer_em_present"],v))
    return {"protocol":PROTOCOL,"dev_fixture_sha256":digest(dev),"fit_fixture_sha256":digest(fixture),
            "threshold_grid":list(THRESHOLDS),"threshold":chosen,"grid_metrics":scope,"raw_sha256":hashes}


def baseline_scores(work,manifest,label,spans,keys,hashes):
    protocol=keys[SEEDS[0],GROUNDED]["protocol"]
    cases=read(manifest)["cases"]
    order=[(q["id"],s) for q in cases for s in ("present","missing")]
    data={}
    for objective in (GROUNDED,ANSWER_ONLY):
        for seed in SEEDS:
            rows=[]
            for shard,(a,b) in enumerate(spans):
                if label=="exact":
                    path=work/f"answer-abstention-eval-{seed}-{objective}-8192-{shard}.json"
                else:
                    path=work/f"native-generation-eval-{seed}-{objective}-{shard}-protected.json"
                r=read(path)
                hashes[path.stem]=digest(path)
                assert all(r[k]==v for k,v in keys[seed,objective].items() if k!="protocol")
                assert r["test_fixture_sha256"]==digest(manifest)
                if label=="native":
                    assert r["split_policy"]=="protected" and r["fit_protocol"]==protocol
                else:
                    assert r["protocol"]==protocol
                raw=r["results"]["protected"]
                assert raw["exact_future_mutation_logits"]==513024 and r["shard"]==shard
                assert [(t["id"],t["status"]) for t in raw["records"]]==order[a:b]
                rows.extend(raw["records"])
            data[seed,objective]=metrics(rows)
    return data


def summarize(work):
    frozen=work/"abstention-threshold-choice.json"
    choice=read(frozen)
    assert choice==calibrate(work), "frozen threshold does not reproduce its development data"
    assert choice["protocol"]==PROTOCOL and choice["threshold"] in THRESHOLDS
    fit=work/"answer-abstention-fit"/"manifest.json"
    keys,_,hashes=receipts(work,fit)
    assert choice["fit_fixture_sha256"]==digest(fit)
    results={}
    for label,spans in (("exact",PORTIONS[8192]),("native",CHUNKS)):
        folder=work/("candidate-free-deletion" if label=="exact" else "native-generation")
        manifest=folder/"manifest.json"
        spec=read(manifest)
        cases=spec["cases"]
        assert len(cases)==(60 if label=="exact" else 116)
        dev=read(work/"abstention-calibration"/"manifest.json")
        for key in ("id","family"):
            assert {r[key] for r in dev["cases"]}.isdisjoint(r[key] for r in cases)
        if label=="exact":
            assert read(fit)["reference_sha256"]["exact"]==digest(manifest)
        else:
            assert read(fit)["reference_sha256"]["native"]==spec["native_manifest_sha256"]
        converted=audit_evidence(work,manifest,label,spans,keys,hashes,choice["threshold"],digest(frozen))
        guided={seed:scoring_rows(rows,choice["threshold"]) for seed,rows in converted.items()}
        baseline=baseline_scores(work,manifest,label,spans,keys,hashes)
        masks={"all":np.ones(len(cases),dtype=bool)}
        if label=="exact":
            masks["clean"]=np.asarray([not r["same_witness_elsewhere"] for r in cases])
        else:
            masks["terminal_retained"]=np.asarray([not r["terminal_missing"] for r in cases])
        families=np.asarray([r["family"] for r in cases])
        results[label]={}
        methods={"threshold":guided}
        for arm in (GROUNDED,ANSWER_ONLY):
            methods[arm]={seed:baseline[seed,arm] for seed in SEEDS}
        for cohort,mask in masks.items():
            mode={arm:{key:np.stack([per_seed[seed][key][mask] for seed in SEEDS])
                       for key in per_seed[SEEDS[0]]}
                  for arm,per_seed in methods.items()}
            effects={arm:{k:continuous_interval(mode["threshold"][k]-v,families[mask]) for k,v in mode[arm].items()}
                     for arm in (GROUNDED,ANSWER_ONLY)}
            index = np.flatnonzero(mask)
            ceilings = diagnostic_ceilings([converted[s][2 * i + status]
                                            for s in SEEDS for i in index for status in (0, 1)])
            assert float(mode["threshold"]["pair_correct"].mean()) <= ceilings["shared_threshold_joint"]
            results[label][cohort]={"size":int(mask.sum()), "diagnostic_ceilings":ceilings,
                "metrics":{arm:{k:{"mean":float(v.mean()),"by_seed":v.mean(axis=1).tolist()} for k,v in data.items()}
                           for arm,data in mode.items()},"effects":effects}
    primary=results["native"]["all"]["effects"]
    joint=primary[GROUNDED]["pair_correct"]
    passed=(joint["mean_delta"]>=.05 and joint["paired_family_bootstrap95_given_seeds"][0]>0.
            and sum(d>0 for d in joint["by_seed"])>=2
            and primary[ANSWER_ONLY]["answer_em_present"]["paired_family_bootstrap95_given_seeds"][0]>-.05)
    hashes.update(choice["raw_sha256"])
    return {"protocol":PROTOCOL,"threshold":choice["threshold"],"calibration_sha256":digest(frozen),
            "primary_gate":passed,"raw_sha256":hashes,"results":results}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("calibrate","summarize"))
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,(calibrate if a.mode=="calibrate" else summarize)(a.work))

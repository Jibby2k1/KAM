#!/usr/bin/env python3
"""Replay the paired question-conditioned routing and model quality gates."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import SEEDS, digest
from kam_math_kl_protocol import write_json
from kam_route_supervision_protocol import LAYERS, OBJECTIVES
from prepare_kam_evidence_loss import read
from prepare_kam_query_routing_fit import CUES, PROTOCOL
from summarize_kam_distant_ablation import continuous_interval, margin_panel
from summarize_kam_pretrained_endpoint_selection import family_difference
from summarize_kam_route_query_specificity import family_components

MATCHED = ("source_checkpoint_sha256", "initial_adapter_sha256", "exposure_sha256", "teacher_sha256",
           "position_plan_sha256", "evidence_manifest_sha256", "evidence_exposure_sha256", "endpoint_weight",
           "query_route_fixture_sha256", "query_route_exposure_sha256")


def collect(work, paths):
    head = read(paths["route"])["pairs"]
    receipts, hashes = {}, {}
    for seed in SEEDS:
        matched = None
        for objective, weight in zip(OBJECTIVES, (0.,.1), strict=True):
            name = f"{seed}-{objective}"
            train = work/f"question-route-train-{name}.json"
            ev = work/f"question-route-eval-{name}.json"
            fit, outcome = map(read,(train,ev))
            assert (fit["protocol"],fit["seed"],fit["objective"],fit["route_weight"]) == (PROTOCOL,seed,objective,weight)
            assert all(fit[k]==outcome[k] for k in MATCHED)
            assert fit["adapter_sha256"]==outcome["checkpoint_sha256"]
            assert fit["query_route_fixture_sha256"]==digest(paths["fit"])
            assert outcome["fixture_sha256"]==digest(paths["route"])
            assert outcome["quality_fixtures"]=={paths[k].name:digest(paths[k]) for k in ("pg19","musique","hotpot")}
            assert [r["step"] for r in fit["history"]]==[1,3,8,16,32,64,96,128]
            keys = {k:fit[k] for k in MATCHED}
            if matched is None:
                matched = keys
            else:
                assert matched==keys
            for tag,_,_ in CUES:
                assert [r["id"] for r in outcome["route_outcomes"][tag]]==[r["id"] for r in head]
            receipts[seed,objective] = outcome
            hashes.update({p.stem:digest(p) for p in (train,ev)})
            if seed==SEEDS[0]:
                trial = work/f"question-route-train-{name}-pilot.json"
                pilot = read(trial)
                assert all(pilot[k]==fit[k] for k in MATCHED) and [r["step"] for r in pilot["history"]]==[1,2,3]
                hashes[trial.stem] = digest(trial)
    return receipts, hashes


def coverage(data, pairs):
    raw={}
    groups=family_components(pairs)
    linkage=np.asarray([p["linked"] for p in pairs])
    for objective in OBJECTIVES:
        a={}
        for name,orientation,query in CUES:
            batches=[data[seed,objective]["route_outcomes"][name] for seed in SEEDS]
            layers=[[[row["hits"][str(layer)] for layer in LAYERS] for row in slab] for slab in batches]
            gold="site_a" if orientation^query==0 else "site_b"
            alternative="site_b" if gold=="site_a" else "site_a"
            assert all(layer["heads"]==32 and 0<=layer["both"]<=min(layer[gold],layer[alternative])
                       and layer[gold]+layer[alternative]-layer["both"]<=32
                       for slab in layers for row in slab for layer in row)
            a[name]=np.array([[[(l[gold]-l[alternative])/l["heads"] for l in row] for row in slab] for slab in layers])
        raw[objective]=np.mean(list(a.values()),axis=0)
    control,new=OBJECTIVES
    result={}
    for label,mask in {"overall":np.ones_like(linkage),"linked":linkage,"unlinked":~linkage}.items():
        effect=raw[new][:,mask]-raw[control][:,mask]
        result[label] = {name:continuous_interval(raw[name][:,mask].mean(-1),groups[mask]) for name in OBJECTIVES} | {
            "matched_delta":continuous_interval(effect.mean(-1),groups[mask]),
            "effect_by_layer":dict(zip(LAYERS,effect.mean(axis=(0,1)).tolist(),strict=True)),
            "pairs":int(mask.sum()),"clusters":len(set(groups[mask]))}
    return result


def quality(data, paths):
    book_keys = [r["id"] for r in read(paths["pg19"])["pg19"]]
    results={}
    native, hot = map(read,(paths["musique"],paths["hotpot"]))
    for w in ("4096","8192"):
        questions={"musique":native["fixture"][w]["questions"]}
        if w=="8192":
            questions["hotpot"]=hot["questions"]
        results[w]={}
        for policy in ("protected","flash"):
            cells={name:[data[seed,name]["quality_outcomes"][w][policy] for seed in SEEDS] for name in OBJECTIVES}
            result={"pg19_perplexity":{}}
            for arm, entries in cells.items():
                assert all([b["id"] for b in r["pg19"]]==book_keys for r in entries)
                losses=np.asarray([[b["nll"] for b in r["pg19"]] for r in entries])
                assert np.isfinite(losses).all()
                result["pg19_perplexity"][arm]=float(np.exp(losses.mean()))
            for label, rows in questions.items():
                expected=[(r["id"],r["family"],i) for r in rows for i in (0,1)]
                linked=np.asarray([r["anchored_foil"] for r in rows],dtype=bool)
                family=np.asarray([r["family"] for r in rows])
                acc={arm:np.stack([margin_panel(panel[label],expected,exact=True)>0 for panel in entries])
                     for arm,entries in cells.items()}
                result[label]={}
                for cohort, mask in {"overall":np.ones_like(linked),"linked":linked,"unlinked":~linked}.items():
                    ctrl,new=(acc[obj][:,mask] for obj in OBJECTIVES)
                    result[label][cohort] = {OBJECTIVES[0]:float(ctrl.mean()),OBJECTIVES[1]:float(new.mean()),
                                             "delta":family_difference(new,ctrl,family[mask])}
            results[w][policy]=result
    return results


def summarize(work):
    paths={"fit":work/"question-route-fit"/"train-manifest.json","route":work/"question-route-fit"/"native-manifest.json",
           "pg19":work/"transfer-manifest.json","musique":work/"musique-lexical-challenge-train-v2"/"manifest.json",
           "hotpot":work/"replication-manifest.json"}
    data, hashes = collect(work,paths)
    route = coverage(data, read(paths["route"])["pairs"])
    decisions = route["overall"]["matched_delta"]
    endpoints = quality(data,paths)
    final = endpoints["8192"]["protected"]
    ppl = final["pg19_perplexity"]
    quality_pass = ppl[OBJECTIVES[1]]/ppl[OBJECTIVES[0]] <= 1.01 and all(
        final[key]["overall"]["delta"]["paired_family_bootstrap95_given_seeds"][0]>-.05 for key in ("musique","hotpot"))
    return {"protocol":PROTOCOL,"raw_sha256":hashes,"routing":route,"heldout":endpoints,
            "route_pass":decisions["mean_delta"]>=.10 and decisions["paired_family_bootstrap95_given_seeds"][0]>0
                         and all(r>0 for r in decisions["by_seed"]), "accuracy_preservation_pass":quality_pass}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    write_json(a.output,summarize(a.work))

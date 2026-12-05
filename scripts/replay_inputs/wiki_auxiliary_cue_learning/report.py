"""Verify paired auxiliary-objective receipts and summarize held cue effects."""
from argparse import ArgumentParser
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

import numpy as np

SEEDS=("881431","881449","881461")
FRONTS=("local6","recurrent")
MODES=("ordinary","intact","erased")
ARMS=("dot","kam","live_qk")
AGES=("0","64","256","1024","4096")
ROLES=("fresh","historical")
PROBES=("restore","restore_earlier","remove","remove_earlier")


def read(path):
    return json.loads(path.read_text())


def load(location):
    if location.is_file():
        return json.loads(gzip.decompress(location.read_bytes()))
    trials={s:{f:{m:{k:read(location/"rows"/s/f/m/f"{k}.safe.json") for k in ("fit","held")}
                         for m in MODES} for f in FRONTS} for s in SEEDS}
    names={"tape":"tape","aux":"aux_source","fresh":"fresh_source","historical":"historical_source","cache":"cache"}
    return {"trial":trials,**{k:read(location/f"{v}.safe.json") for k,v in names.items()}}


def verify(data):
    trial=data["trial"]
    assert data["aux"]["count"]>=1024 and data["aux"]["registered_source_gate"]
    fresh=data["fresh"]["roles"]["fresh"]
    assert fresh["groups"]==128 and 768<=fresh["items"]<=1024 and data["fresh"]["capacity_gate"]
    assert data["fresh"]["excluded_prior_held_ordinals"]==512
    pins={data[k]["tape_sha256"] for k in ("aux","fresh","historical","cache")}
    assert len(pins)==1
    test_role=data["historical"]["roles"]["test"]
    assert test_role["capacity_passed"]
    role_source={"fresh":fresh,"historical":test_role}
    assert data["cache"]["selected_weight"]==data["cache"]["grid"][int(np.argmin(data["cache"]["validation_clean"]))]
    for s in SEEDS:
        fits=[trial[s][f][m]["fit"] for f in FRONTS for m in MODES]
        for k in ("ordinary_order","auxiliary_order","auxiliary_target_slots"):
            assert len({t[k] for t in fits})==1
        for f in FRONTS:
            for m in MODES:
                fit,held=(trial[s][f][m][k] for k in ("fit","held"))
                assert {fit["tape_sha256"],held["tape_sha256"]}==pins
                assert fit["auxiliary_source"]==data["aux"]["wire_sha256"]
                assert (fit["ordinary_targets"],fit["auxiliary_windows"])==(16777216,32768)
                assert 32768*5 <= fit["auxiliary_target_slots"] <= 32768*12
                assert fit["arms"]["kam"]["initial_sha256"]==fit["arms"]["live_qk"]["initial_sha256"]
                assert held["cue_roles"]==role_source
                assert sum(held["ordinary_targets_per_article"])==data["tape"]["test"]["targets"]
                for a in ARMS:
                    center=trial[s][f]["ordinary"]["fit"]["arms"][a]["initial_sha256"]
                    assert center==fit["arms"][a]["initial_sha256"]
                    assert fit["arms"][a]["trainable_parameters"]==(39756 if a=="dot" else 39714)+(6144 if f=="local6" else 6104)
                    assert set(fit["arms"][a]["ages"])==set(AGES)
                    times=[fit["arms"][a]["ages"][z]["optimizer_seconds"] for z in AGES]
                    assert times==sorted(times) and times[-1]>0
                    assert set(held["arms"][a])==set(AGES)
                    for z in AGES:
                        q=held["arms"][a][z]
                        ordinary=q["ordinary"]
                        assert isfinite(ordinary["nll"])
                        assert abs(sum(ordinary["loss_per_article"])/sum(held["ordinary_targets_per_article"])-ordinary["nll"])<1e-9
                        for role,case in q["cue"].items():
                            assert sum(case["words"])==role_source[role]["items"]
                            assert len(case["words"])==role_source[role]["groups"]
                            ref=trial[SEEDS[0]]["local6"]["ordinary"]["held"]["arms"]["dot"]["0"]["cue"][role]
                            assert case["targets"]==ref["targets"]==data["cache"]["roles"][role]["targets_per_article"]
                            assert case["words"]==ref["words"]
                            want={"clean","cue","sham","local16","cue_distance","sham_distance","state_norm"}
                            if z in ("256","1024","4096"):
                                want.update(PROBES)
                            assert set(case["sum_per_article"])==want
                            if f=="local6":
                                assert not any(case["sum_per_article"]["cue_distance"])
                                assert not any(case["sum_per_article"]["sham_distance"])
    assert len({trial[s]["local6"]["ordinary"]["fit"]["ordinary_order"] for s in SEEDS})==3
    assert len({trial[s]["local6"]["ordinary"]["fit"]["auxiliary_order"] for s in SEEDS})==3


def pair(vals):
    mid=mean(vals)
    spread=4.3026527299*stdev(vals)/len(vals)**.5
    return {"mean":mid,"by_seed":vals,"seed_95_interval":[mid-spread,mid+spread]}


def cluster(x,n,draw):
    n=np.asarray(n)
    x=np.asarray(x)
    p=pair((x.sum(1)/n.sum()).tolist())
    articles=x.mean(0)
    resampled=articles[draw].sum(1)/n[draw].sum(1)
    return {**p,"fixed_seed_article_95_interval":np.quantile(resampled,(.025,.975)).tolist()}


def estimate(data):
    trial=data["trial"]
    ref=trial[SEEDS[0]]["local6"]["ordinary"]["held"]["arms"]["dot"]["4096"]["cue"]
    rng=np.random.default_rng(173901)
    draw={r:rng.integers(0,len(ref[r]["targets"]),(10000,len(ref[r]["targets"]))) for r in ROLES}
    cohorts={r:{"targets":ref[r]["targets"],"words":ref[r]["words"]} for r in ROLES}
    def cue(f,m,a,z,r):
        return [trial[s][f][m]["held"]["arms"][a][z]["cue"][r] for s in SEEDS]
    def ordinary(f,m,a,z):
        return [trial[s][f][m]["held"]["arms"][a][z]["ordinary"]["nll"] for s in SEEDS]
    def vectors(f,m,a,z,r,k,field="sum_per_article"):
        return np.asarray([row[field][k] for row in cue(f,m,a,z,r)])
    def penalty(f,m,a,z,r,field="sum_per_article"):
        return vectors(f,m,a,z,r,"cue",field)-vectors(f,m,a,z,r,"sham",field)
    def stats(values,r,key="targets"):
        return cluster(values,cohorts[r][key],draw[r])
    cells={}
    for f in FRONTS:
        for m in MODES:
            for a in ARMS:
                timeline={}
                for z in AGES:
                    cell={"ordinary_nll":pair(ordinary(f,m,a,z)),
                          "optimizer_seconds":[trial[s][f][m]["fit"]["arms"][a]["ages"][z]["optimizer_seconds"] for s in SEEDS],"cue":{}}
                    for r in ROLES:
                        x=cue(f,m,a,z,r)
                        fit_metrics={k:stats(vectors(f,m,a,z,r,k),r) for k in x[0]["sum_per_article"]}
                        unigrams={k:stats(vectors(f,m,a,z,r,k,"first_byte_sum_per_article"),r,"words")
                                  for k in x[0]["first_byte_sum_per_article"]}
                        result={"word_bytes":fit_metrics,"first_byte":unigrams,
                                "cue_penalty":stats(penalty(f,m,a,z,r),r)}
                        if z in ("256","1024","4096"):
                            result["state_exchange"]={}
                            for name,test,base in (("restoration","restore","cue"),("removal","remove","clean"),
                                                  ("earlier_restoration","restore_earlier","cue"),("earlier_removal","remove_earlier","clean")):
                                result["state_exchange"][name]=stats(vectors(f,m,a,z,r,test)-vectors(f,m,a,z,r,base),r)
                        cell["cue"][r]=result
                    timeline[z]=cell
                cells[f"{f}/{m}/{a}"]=timeline
    decisions={}
    for a in ARMS:
        for z in AGES:
            for r in ROLES:
                recur=penalty("recurrent","intact",a,z,r)-penalty("recurrent","erased",a,z,r)
                local=penalty("local6","intact",a,z,r)-penalty("local6","erased",a,z,r)
                clean=vectors("recurrent","intact",a,z,r,"clean")-vectors("recurrent","erased",a,z,r,"clean")
                def first(f):
                    return (penalty(f,"intact",a,z,r,"first_byte_sum_per_article")
                            -penalty(f,"erased",a,z,r,"first_byte_sum_per_article"))
                decisions[f"{a}/{z}/{r}"]={"intact_minus_erased_recurrent":stats(recur,r),
                                           "intact_minus_erased_local6":stats(local,r),
                                           "interaction_recurrent_minus_local6":stats(recur-local,r),
                                           "first_byte_interaction":stats(first("recurrent")-first("local6"),r,"words"),
                                           "clean_recurrent_intact_minus_erased":stats(clean,r)}
    head=decisions["dot/4096/fresh"]
    primary=head["interaction_recurrent_minus_local6"]
    nll_rec=[u-v for u,v in zip(ordinary("recurrent","intact","dot","4096"),
                                 ordinary("recurrent","ordinary","dot","4096"),strict=True)]
    swap=cells["recurrent/intact/dot"]["4096"]["cue"]["fresh"]["state_exchange"]
    silu={}
    for f in FRONTS:
        for m in MODES:
            silu[f"{f}/{m}"]={r:stats(penalty(f,m,"live_qk","4096",r)-penalty(f,m,"kam","4096",r),r) for r in ROLES}
    return {"cells":cells,"contrasts":decisions,"silu_minus_identity_cue_response":silu,
            "ordinary_nll_recurrent_intact_minus_ordinary":pair(nll_rec),
            "gates":{"primary_interaction":primary["mean"]>=.003 and min(primary["by_seed"])>0
                     and primary["seed_95_interval"][0]>0,
                     "clean_word_gain":head["clean_recurrent_intact_minus_erased"]["mean"]<0.,
                     "state_exchange_predicted_directions":swap["restoration"]["mean"]<0.
                          and swap["removal"]["mean"]>0.,
                     "ordinary_tolerance":mean(nll_rec)<=.015}}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    data=load(a.source)
    verify(data)
    a.summary.write_text(json.dumps(estimate(data),sort_keys=True,allow_nan=False)+"\n")
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(data,sort_keys=True,allow_nan=False)+"\n").encode(),mtime=0))

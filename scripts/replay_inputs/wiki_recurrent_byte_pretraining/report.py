"""Verify portable WikiText measurements and calculate matched uncertainty."""
from argparse import ArgumentParser
import gzip
import json
from math import log
from pathlib import Path
from statistics import mean, stdev

import numpy as np

SEEDS = ("881431", "881449", "881461")
FRONTS = ("local6", "local16", "recurrent")
ARCH = ("dot", "kam", "live_qk")
AGES = ("0", "64", "256", "1024", "4096")
SIZES = {"local6":6144,"local16":5984,"recurrent":6104}
ROLES = ("validation","test")
CONDITIONS = ("clean","cue","sham","local16","cue_distance","sham_distance","state_norm")
PROBE = ("restore","restore_earlier","remove","remove_earlier")


def read(path):
    return json.loads(path.read_text())


def load(location):
    if location.is_file():
        return json.loads(gzip.decompress(location.read_bytes()))
    return {"trials":{s:{f:{kind:read(location/"rows"/s/f/f"{kind}.safe.json")
                            for kind in ("fit","held","cue")} for f in FRONTS} for s in SEEDS},
            "tape":read(location/"tape.safe.json"),
            "tape_sha256":read(location/"tape-pin.safe.json")["sha256"],
            "cue":read(location/"cue_source.safe.json"),
            "count":read(location/"count.safe.json"),
            "history":{s:read(location/"rows"/s/"recurrent"/"history.safe.json") for s in SEEDS}}


def validate(data):
    trial = data["trials"]
    tape, pin, cohort, counts = (data[k] for k in ("tape","tape_sha256","cue","count"))
    assert len(pin)==64 and pin==cohort["tape_sha256"]==counts["tape_sha256"]
    assert (tape["train"]["windows"],tape["train"]["targets"]) == (131072,16777216)
    assert counts["selected_order"] == int(np.argmin(counts["validation_nll_by_order"]))
    assert all(r["capacity_passed"] for r in cohort["roles"].values())
    history = data["history"]
    assert len({row["index_sha256"] for row in history.values()})==1
    assert len({tuple(row["article_windows"]) for row in history.values()})==1
    for row in history.values():
        assert row["tape_sha256"]==pin and sum(row["article_windows"])==1024
        for a in ARCH:
            assert set(row["arms"][a])=={"256","1024","4096"}
            for age in row["arms"][a].values():
                assert set(age)=={"native","16","32"}
                for cond in age:
                    assert len(age[cond])==3
                    assert all(len(col)==len(row["article_windows"]) for col in age[cond])
    assert len({trial[s][f]["fit"]["order_sha256"] for s in SEEDS for f in FRONTS})==3
    assert len({trial[s][f]["fit"]["validation_sha256"] for s in SEEDS for f in FRONTS})==1
    all_targets = trial[SEEDS[0]]["local16"]["held"]["targets_per_article"]
    assert len(all_targets)==tape["test"]["article_ids"] and sum(all_targets)==tape["test"]["targets"]
    for s in SEEDS:
        assert len({trial[s][f]["fit"]["order_sha256"] for f in FRONTS})==1
        for a in ARCH:
            for f in FRONTS:
                same = trial[s]["local6"]["held"]["arms"][a]["0"]["nll"]
                other = trial[s][f]["held"]["arms"][a]["0"]["nll"]
                assert abs(same-other)<1e-8
        for f in FRONTS:
            fit, held, edit = (trial[s][f][k] for k in ("fit","held","cue"))
            assert all(part["tape_sha256"]==pin for part in (fit,held,edit))
            assert fit["targets"] == tape["train"]["targets"] and held["targets_per_article"]==all_targets
            assert fit["arms"]["kam"]["initial_sha256"]==fit["arms"]["live_qk"]["initial_sha256"]
            assert edit["source"]==cohort["roles"] and set(edit["source"])==set(ROLES)
            for a in ARCH:
                check = fit["arms"][a]
                assert check["trainable_parameters"]==(39756 if a=="dot" else 39714)+SIZES[f]
                assert set(check["ages"])==set(AGES)
                present = [check["ages"][z]["optimizer_seconds"] for z in AGES]
                assert present==sorted(present) and present[-1]>0
                assert set(held["arms"][a])==set(edit["arms"][a])==set(AGES)
                for age in AGES:
                    logrow = held["arms"][a][age]
                    assert len(logrow["loss_per_article"])==len(all_targets)
                    assert abs(sum(logrow["loss_per_article"])/sum(all_targets)-logrow["nll"])<1e-10
                    assert set(edit["arms"][a][age])==set(ROLES)
                    for role,row in edit["arms"][a][age].items():
                        assert len(row["words"])==cohort["roles"][role]["groups"]
                        assert sum(row["words"])==cohort["roles"][role]["items"]
                        ref=trial[SEEDS[0]]["local16"]["cue"]["arms"]["dot"]["0"][role]
                        assert row["targets"]==ref["targets"] and row["words"]==ref["words"]
                        want=set(CONDITIONS + (PROBE if age in ("256","1024","4096") else ()))
                        assert set(row["sum_per_article"])==want
                        if f!="recurrent":
                            for key in ("cue_distance","sham_distance"):
                                assert not any(row["sum_per_article"][key])


def paired(vals):
    avg = mean(vals)
    span = 4.302652729911275 * stdev(vals) / len(vals)**.5
    return {"mean":avg,"by_seed":vals,"seed_95_interval":[avg-span,avg+span]}


def cluster_interval(sums, targets, rng):
    ids = rng.integers(0,len(targets),(10000,len(targets)))
    stats = np.asarray(sums)[ids].sum(1) / np.asarray(targets)[ids].sum(1)
    return np.quantile(stats,(.025,.975)).tolist()


def evaluate(data):
    trial = data["trials"]
    cuts = {}
    effects = {}
    rng = np.random.default_rng(187274)
    for a in ARCH:
        for f in FRONTS:
            ages = {}
            for age in AGES:
                rows = [trial[s][f]["held"]["arms"][a][age] for s in SEEDS]
                timeline = [trial[s][f]["fit"]["arms"][a]["ages"][age] for s in SEEDS]
                cue = [trial[s][f]["cue"]["arms"][a][age]["test"] for s in SEEDS]
                n = sum(cue[0]["targets"])
                signals = {k:paired([sum(v["sum_per_article"][k])/n for v in cue])
                           for k in cue[0]["sum_per_article"]}
                first = {k:paired([sum(v["first_byte_sum_per_article"][k])/sum(v["words"]) for v in cue])
                         for k in cue[0]["first_byte_sum_per_article"]}
                times = [v["optimizer_seconds"] for v in timeline]
                ages[age]={"nll":paired([v["nll"] for v in rows]),
                           "cue_loss_or_distance_per_byte":signals, "cue_first_byte":first,
                           "validation_geometry":{k:paired([v["geometry"][k] for v in timeline])
                                                  for k in timeline[0]["geometry"]},
                           "optimizer_seconds":times}
            cuts[f"{f}/{a}"]=ages
        effect = {}
        for age in AGES:
            r, l = ([trial[s][f]["held"]["arms"][a][age] for s in SEEDS]
                    for f in ("recurrent","local16"))
            primary = paired([u["nll"]-v["nll"] for u,v in zip(r,l,strict=True)])
            targets=trial[SEEDS[0]]["local16"]["held"]["targets_per_article"]
            vector=np.asarray([q["loss_per_article"] for q in r])-np.asarray([q["loss_per_article"] for q in l])
            primary["fixed_seed_article_bootstrap_95_interval"]=cluster_interval(vector.mean(0),targets,rng)
            effect[age]=primary
        effects[a]=effect
    alternate = {}
    for a in ARCH:
        for age in AGES:
            recurrent=[trial[s]["recurrent"]["held"]["arms"][a][age]["nll"] for s in SEEDS]
            six=[trial[s]["local6"]["held"]["arms"][a][age]["nll"] for s in SEEDS]
            alternate[f"{a}/{age}"]=paired([r-l for r,l in zip(recurrent,six,strict=True)])
    secondary = {}
    for f in FRONTS:
        arm = []
        for s in SEEDS:
            visit = trial[s][f]
            arm.append(visit["held"]["arms"]["live_qk"]["4096"]["nll"]-
                       visit["held"]["arms"]["kam"]["4096"]["nll"])
        secondary[f]=paired(arm)
    cue_effect = {}
    for a in ARCH:
        for age in AGES:
            rows = [trial[s]["recurrent"]["cue"]["arms"][a][age]["test"] for s in SEEDS]
            other = [trial[s]["local16"]["cue"]["arms"][a][age]["test"] for s in SEEDS]
            target = rows[0]["targets"]
            n=sum(target)
            rx=np.asarray([v["sum_per_article"]["cue"] for v in rows])-np.asarray([v["sum_per_article"]["sham"] for v in rows])
            lx=np.asarray([v["sum_per_article"]["cue"] for v in other])-np.asarray([v["sum_per_article"]["sham"] for v in other])
            def stats(x):
                summary=paired((x.sum(1)/n).tolist())
                summary["fixed_seed_article_bootstrap_95_interval"]=cluster_interval(x.mean(0),target,rng)
                return summary
            result = {"recurrent_cue_penalty":stats(rx),"local_cue_penalty":stats(lx),
                      "recurrent_minus_wide_cue_penalty":stats(rx-lx)}
            if age in ("256","1024","4096"):
                clean=np.asarray([v["sum_per_article"]["restore"] for v in rows])
                sham=np.asarray([v["sum_per_article"]["restore_earlier"] for v in rows])
                edited=np.asarray([v["sum_per_article"]["remove"] for v in rows])
                earlier=np.asarray([v["sum_per_article"]["remove_earlier"] for v in rows])
                native_cue=np.asarray([v["sum_per_article"]["cue"] for v in rows])
                native_clean=np.asarray([v["sum_per_article"]["clean"] for v in rows])
                result.update({"restore_minus_earlier":stats(clean-sham),"remove_minus_earlier":stats(edited-earlier),
                               "restore_minus_unpatched":stats(clean-native_cue),
                               "remove_minus_unpatched":stats(edited-native_clean)})
            cue_effect[f"{a}/{age}"]=result
    history_effect = {}
    h = data["history"]
    targets = np.asarray(h[SEEDS[0]]["article_windows"])
    for a in ARCH:
        for age in ("256","1024","4096"):
            delta = {}
            for cap in ("16","32"):
                stats = {}
                for dimension,width in enumerate((128,16,96)):
                    vector=np.asarray([h[s]["arms"][a][age][cap][dimension] for s in SEEDS]) - np.asarray(
                        [h[s]["arms"][a][age]["native"][dimension] for s in SEEDS])
                    c = paired((vector.sum(1)/(width*targets.sum())).tolist())
                    c["fixed_seed_article_bootstrap_95_interval"] = cluster_interval(vector.mean(0),targets*width,rng)
                    stats[("all","first16","final96")[dimension]] = c
                delta[cap] = stats
            history_effect[f"{a}/{age}"] = delta
    p=effects["dot"]["4096"]
    gate=p["mean"]<=-.010 and max(p["by_seed"])<0 and p["seed_95_interval"][1]<0
    return {"ages":list(AGES),"seed_order":list(SEEDS),"endpoints":cuts,"native_nll_recurrent_minus_local16":effects,
            "silu_minus_identity_kam":secondary,"cue_effects":cue_effect,
            "ordinary_dot_gate_passed":bool(gate),"nats_per_bit":log(2),
            "native_nll_recurrent_minus_local6":alternate,"history_effects":history_effect}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("--archive",type=Path)
    a=p.parse_args()
    data=load(a.source)
    validate(data)
    a.summary.write_text(json.dumps(evaluate(data),sort_keys=True,allow_nan=False)+"\n")
    if a.archive:
        a.archive.write_bytes(gzip.compress((json.dumps(data,sort_keys=True,allow_nan=False)+"\n").encode(),mtime=0))

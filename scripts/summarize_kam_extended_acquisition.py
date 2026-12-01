#!/usr/bin/env python3
"""Pair skill acquisition and longer held-out losses across fit seeds."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from kam_extended_acquisition import ARMS, BATCH, PANELS, PROTOCOL, SEEDS, STEPS, TASKS, file_hash
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from summarize_kam_mixed_rotary_replication import paired_intervals

HIDDEN = "hidden-regime"
REGRESSION = "unseen-regression"


def average_curve(values, ages):
    return float(np.dot(np.diff(ages),(values[:-1]+values[1:])*.5)/(ages[-1]-ages[0]))


def sustained(values, ages, threshold, increasing, keep):
    attainment = values>=threshold if increasing else values<=threshold
    for n in range(len(ages)-keep+1):
        if all(attainment[n:n+keep]):
            return int(ages[n])
    return None


def report_trajectory(trace, rules, flops):
    ages = np.asarray(sorted(map(int, trace)),dtype=int)
    parsed = {}
    for width in ("48","80"):
        for task in TASKS:
            metric = "nmse" if task==REGRESSION else "accuracy"
            field = {"nmse":"regression_nmse_thresholds","hidden":"hidden_accuracy_thresholds"}
            rule = rules[field["nmse" if task==REGRESSION else "hidden"]] if task in (HIDDEN,REGRESSION) else rules["accuracy_thresholds"]
            samples = np.asarray([trace[str(age)]["validation"][width][task][metric] for age in ages],dtype=float)
            times = {str(c): sustained(samples,ages,c,metric=="accuracy",rules["retention_count"]) for c in rule}
            times_fit = {c: ({"step":t,"labels":t*BATCH,"estimated_train_flops":t*flops}
                             if t is not None else None) for c,t in times.items()}
            final = {"metric":metric,"thresholds":times_fit,"horizon":int(ages[-1]),"values":samples.tolist(),
                     "update_weighted_mean":average_curve(samples,ages),
                     "log_update_weighted_mean":average_curve(samples,np.log1p(ages))}
            parsed.setdefault(width,{})[task] = final
    return parsed


def profile_order(left,right,tasknames):
    together, opposite = 0,0
    key = {name:list(left[name]["thresholds"])[1] for name in tasknames}
    for a,b in combinations(tasknames,2):
        u,v = [x[n]["thresholds"][key[n]] for x,n in ((left,a),(left,b))]
        y,z = [x[n]["thresholds"][key[n]] for x,n in ((right,a),(right,b))]
        if any(x is None for x in (u,v,y,z)):
            continue
        du,dy = u["step"]-v["step"],y["step"]-z["step"]
        together += int(du*dy>0)
        opposite += int(du*dy<0)
    return {"concordant":together,"discordant":opposite,"comparable_untied_pairs":together+opposite,
            "order_agreement":together/(together+opposite) if together+opposite else None}


def summarize(work,output):
    manifest = work/"manifest.json"
    signature = file_hash(manifest)
    lock = read(manifest)
    assert lock["protocol"]==PROTOCOL
    rows,receipts,hardware = {},{},set()
    for seed in SEEDS:
        train = None
        for arm in ARMS:
            path = work/f"ld-extended-{arm}-{seed}.json"
            result = read(path)
            assert (result["protocol"],result["manifest_sha256"],result["arm"],result["seed"])==(PROTOCOL,signature,arm,seed)
            assert result["steps"]==STEPS and sorted(map(int,result["trace"]))==lock["steps_measured"]
            assert (result["test_at_matched_arithmetic"] is not None)==(arm=="T1")
            assert (result["test_bank_clamped"] is not None)==arm.startswith("K")
            if train is None:
                train = result["training_sha256"]
            assert train==result["training_sha256"]
            receipts[path.stem] = file_hash(path)
            hardware.add(result["gpu"])
            rows[arm,seed] = result
        width_params,bank_params = (rows[a,seed]["parameters"] for a in ("T1","K1"))
        assert abs(width_params-bank_params)/width_params<.005
    assert len(hardware)==1

    def retrieve(arm,seed,part,width,task,field,source):
        item = rows[arm,seed]
        evaluated = item["test"][part] if source=="native" else item[source]
        v = evaluated[str(width)][task]["examples"][field]
        assert len(v)==PANELS[part][1]
        return v

    def paired(arm,part,width,task,field,source="native"):
        return np.asarray([retrieve(arm,s,part,width,task,field,source) for s in SEEDS],dtype=float)

    findings = {}
    for part in ("test","shifted"):
        for width in PANELS[part][2]:
            for task in TASKS:
                metrics = ("nmse","mse") if task==REGRESSION else ("accuracy","nll")
                if task in (TASKS[0],HIDDEN):
                    metrics = (*metrics,"excess_ce")
                for field in metrics:
                    arrays = {a:paired(a,part,width,task,field) for a in ARMS}
                    comparative = [("K1_minus_T1",arrays["K1"]-arrays["T1"])]
                    if part=="test":
                        comparative.extend([
                            ("K1_minus_T1_matched_estimate",arrays["K1"]-paired("T1",part,width,task,field,
                                                                              "test_at_matched_arithmetic")),
                            ("K1_native_minus_clamped",arrays["K1"]-paired("K1",part,width,task,field,
                                                                           "test_bank_clamped")),
                        ])
                    others = {}
                    if task==REGRESSION:
                        others["zero_predictor"] = float(paired("T1",part,width,task,"zero_nmse").mean())
                    if task==HIDDEN:
                        others["oracle_accuracy"] = float(paired("T1",part,width,task,"oracle_accuracy").mean())
                    if task==TASKS[0]:
                        others.update({k:float(paired("T1",part,width,task,k).mean()) for k in
                                       ("uniform_nll","unigram_nll","bigram_nll","oracle_nll")})
                    findings.setdefault(part,{}).setdefault(str(width),{}).setdefault(task,{})[field] = {
                        "mean":{a:float(v.mean()) for a,v in arrays.items()},"references":others,
                        "contrast":{k:paired_intervals(d,960017) for k,d in comparative},
                    }
    p = lock["primary"]
    primary = {skill:findings[p["panel"]][str(p["width"])][skill][metric]["contrast"]["K1_minus_T1"]
               for skill,metric in ((HIDDEN,"excess_ce"),(REGRESSION,"nmse"))}
    gate = {x:(d["delta"]<=p[margin] and d["paired_seed_and_episode_interval"][1]<0
               and sum(v<0 for v in d["per_seed"])>=p["min_favorable_fit_seeds"])
            for (x,d),margin in zip(primary.items(),("max_hidden_excess_ce_difference",
                                                    "max_regression_nmse_difference"),strict=True)}
    acquisition = {a:{str(s):report_trajectory(rows[a,s]["trace"],lock,lock["estimated_train_flops_per_step"][a]["True"])
                      for s in SEEDS} for a in ARMS}
    progression = {width:{str(s):profile_order(acquisition["K1"][str(s)][width],acquisition["T1"][str(s)][width],TASKS)
                          for s in SEEDS} for width in ("48","80")}
    write_json(output,{
        "protocol":PROTOCOL+"-summary","manifest_sha256":signature,"raw_sha256":receipts,"gpu":next(iter(hardware)),
        "primary":primary,"per_skill_practical_gates":gate,"joint_primary_passed":all(gate.values()),
        "fit_to_test":findings,"acquisition":acquisition,"acquisition_order":progression,"efficiency":{
            a:[{"seed":s,"training_seconds":rows[a,s]["trace"][str(STEPS)]["training_seconds"],
                "peak_gpu_bytes":rows[a,s]["peak_gpu_bytes"],"params":rows[a,s]["parameters"]} for s in SEEDS]
            for a in ARMS},
    })


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    summarize(a.work,a.output)

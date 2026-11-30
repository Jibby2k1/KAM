#!/usr/bin/env python3
"""Measure the exact shared and checkpoint-specific costs of native abstention."""

import argparse
from fractions import Fraction
from itertools import pairwise
from math import ceil
from pathlib import Path

import numpy as np

from analyze_kam_abstention_frontier import cheapest_per_gain, direct, load, lower_hull, number, prefixes, separate_cutoffs
from audit_kam_natural_data import digest
from eval_kam_nq_native_wide import SCORES, SEEDS
from fit_kam_qasper_sufficiency import checkpoint_sweep
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read
from summarize_kam_qasper_abstention import override


PROTOCOL = "kam-nq-retrospective-exact-native-frontier-v1"


def matrix(root, phase, provenance, archive):
    spec = read(root/f"nq-native-{phase}-manifest.json")
    ordered = [case[key]["id"] for case in spec["pairs"] for key in ("supported","unanswerable")]
    rows = load(archive,provenance)
    result = []
    for seed in SEEDS:
        group = [r for i in range(10) for r in rows[f"native-{phase}-{seed}-{i}"]["records"]]
        assert [r["id"] for r in group] == ordered
        result.append(group)
    return {key:np.asarray([[row[key] for row in group] for group in result])
            for key in ("abstained","f1",*SCORES)}


def exact_tables(values, score):
    native = np.arange(values["f1"].shape[1]) % 2 == 1
    cost = [[Fraction(v) if i%2 == 0 else Fraction(0) for i,v in enumerate(row)] for row in values["f1"].tolist()]
    scale = max(value.denominator for row in cost for value in row)
    counts = (int(native.sum())*len(SEEDS),int((~native).sum())*len(SEEDS))
    by_seed = {seed:[(float(s),int(is_native and not a),v.numerator*(scale//v.denominator))
                     for s,is_native,a,v in zip(values[score][i],native,values["abstained"][i],cost[i],strict=True)]
               for i,seed in enumerate(SEEDS)}
    return by_seed,Fraction(100,scale*counts[1]),counts[0]


def exact_frontier(values, score):
    by_seed, scale, count = exact_tables(values,score)
    rows = [item for seed in SEEDS for item in by_seed[seed]]
    path = prefixes(rows)
    assert path == direct(rows,[p.cutoff for p in path[1:]])
    critical = next(p for p in path if p.gain >= ceil(Fraction(count,20)))
    points = cheapest_per_gain(path)
    hull = lower_hull(points)
    target = Fraction(count,20)
    a,b = next((a,b) for a,b in pairwise(hull) if a.gain <= target <= b.gain)
    weight = (target-a.gain)/(b.gain-a.gain)
    cost, gain, improving, _ = separate_cutoffs(by_seed,ceil(target),2)

    def describe(point):
        return {"threshold":point.cutoff,"recovered":point.gain,
                "gain_points":number(Fraction(100*point.gain,count)),
                "cost_points":number(scale*point.cost)}

    return {"points":[describe(p) for p in points],"shared_five_point_target":describe(critical),
            "gain_at_f1_budget":{str(cap): max((describe(p) for p in path if p.cost*scale <= cap),key=lambda r:r["recovered"])
                                 for cap in (0,1,2)},
            "randomized_five_point_cost":number(scale*((1-weight)*a.cost+weight*b.cost)),
            "separate_five_point_target":{"recovered":gain,"improving_seeds":improving,"cost_points":number(scale*cost)}}


def opportunity_ordering(values, name):
    delta = values[name][:,1::2]-values[name][:,::2]
    direction = (delta>0)+.5*(delta==0)
    missed_null = ~values["abstained"][:,1::2]
    positive_support = values["f1"][:,::2]>0
    return {label:{"direction":float(direction[mask].mean()),"matched_presentations":int(mask.sum())} for label,mask in (
        ("all",np.ones_like(missed_null)),("missed_native",missed_null),
        ("missed_native_and_costly_support",missed_null & positive_support))}


def run(root, output):
    sources = {phase:(root/f"nq-native-wide-{provenance}.json",root/f"nq-native-wide-{phase}-outcomes.json.gz")
               for phase,provenance in (("calibration","choice"),("test","summary"))}
    cal,test = (matrix(root,phase,*sources[phase]) for phase in ("calibration","test"))
    native = np.arange(cal["f1"].shape[1]) % 2 == 1
    base = {"answer_f1":cal["f1"],"abstained":cal["abstained"]}
    report = {}
    for name in SCORES:
        chosen = checkpoint_sweep(base,cal[name],native)
        forced = np.stack([override(row,threshold) for row,threshold in zip(test[name],chosen["thresholds"],strict=True)])
        native_gains = forced[:,1::2] & ~test["abstained"][:,1::2]
        support_cost = forced[:,::2]*test["f1"][:,::2]
        report[name] = {"test_frontier":exact_frontier(test,name),"opportunity_ordering":opportunity_ordering(test,name),
            "separate_calibration_cutoffs":chosen,"separate_cutoffs_on_test":{"added_native":int(native_gains.sum()),
                "added_native_by_checkpoint":native_gains.sum(axis=1).tolist(),"added_native_papers":int(native_gains.any(axis=0).sum()),
                "native_gain_points":float(100*native_gains.mean()),"supported_f1_cost_points":float(100*support_cost.mean())}}
    write_json(output,{"protocol":PROTOCOL,"analysis":"retrospective; separate cutoff policies picked only from existing calibration",
        "sources":{p.name:digest(p) for paths in sources.values() for p in paths},"scores":report})


def plot(report, figure):
    import matplotlib.pyplot as plt

    colors = {"original_margin":"#00695c","full_width_probe":"#253b80","paired_only":"#ba5826"}
    labels = {"original_margin":"First-token margin","full_width_probe":"4,096-coordinate probe",
              "paired_only":"32-coordinate probe"}
    fig, axis = plt.subplots(figsize=(8.0,4.4),layout="constrained")
    axis.axvspan(0,2,color="#e8eef6",alpha=.7)
    axis.axhline(5,color="#596376",linestyle="--",linewidth=1)
    axis.text(3.85,5.23,"5-point recovery target",ha="right",fontsize=9,color="#484e5d")
    for name in colors:
        data = report["scores"][name]["test_frontier"]["points"]
        axis.step([p["cost_points"]["decimal"] for p in data],[p["gain_points"]["decimal"] for p in data],
                  where="post",color=colors[name],linewidth=2.15,label=labels[name])
    axis.set(xlim=(0,8.2),ylim=(0,10),xlabel="Supported answer F1 cost (points)",
             ylabel="Additional correct native abstention (points)")
    axis.set_title("Natural Questions native abstention frontier",loc="left",weight="bold")
    axis.spines[["right","top"]].set_visible(False)
    axis.legend(loc="upper left",frameon=False)
    fig.savefig(figure,bbox_inches="tight",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--figure",type=Path)
    args = cli.parse_args()
    run(args.results,args.output)
    if args.figure is not None:
        plot(read(args.output),args.figure)

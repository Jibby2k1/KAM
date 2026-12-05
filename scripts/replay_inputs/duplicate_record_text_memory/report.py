"""Aggregate sealed outcomes, bootstrap source groups and apply the frozen decision."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

SEEDS=(881431,881449,881461)
AGES=(0,64,256,512)
ARMS=("ordinary","flat","grouped")
SOURCES=("wiki","pg19")
DOSES=(1,4,16)
SLICES=("all","conflict","helpful","misleading","unanimous")


def load(path):
    result={}
    seals=set()
    group_ids={}
    counts={}
    for seed in SEEDS:
        for arm in ARMS:
            r=json.loads((path/f"{arm}-{seed}.safe.json").read_text())
            assert (r["arm"],r["seed"])==(arm,seed)
            assert r["columns"]==["nll","tv","gate","count"]
            assert r["doses"]==list(DOSES) and r["slices"]==list(SLICES)
            seals.add(r["seal"])
            for age in AGES:
                for source in SOURCES:
                    item=r["ages"][str(age)]["sources"][source]
                    values=np.asarray(item["tallies"])
                    group_ids.setdefault(source,item["groups"])
                    assert item["groups"]==group_ids[source]
                    assert values.shape==(len(item["groups"]),len(DOSES),len(SLICES),4)
                    counts.setdefault(source,values[...,3])
                    np.testing.assert_array_equal(values[...,3],counts[source])
                    assert values[:,0,0,3].sum()>0
                    if arm!="flat":
                        np.testing.assert_array_equal(values[:,0,:,0],values[:,1,:,0])
                        np.testing.assert_array_equal(values[:,0,:,0],values[:,2,:,0])
                        assert not values[...,1].any()
                    result[arm,seed,age,source]=values
    assert len(seals)==1
    return result,group_ids,seals.pop()


def interval(per_seed, count):
    nonzero=count>0
    numerator=np.asarray(per_seed)[:,nonzero]
    count=count[nonzero]
    e=numerator.mean(0)
    assert len(count)>1
    rng=np.random.default_rng(216721)
    picks=rng.integers(0,len(count),size=(20000,len(count)))
    boots=e[picks].sum(1)/count[picks].sum(1)
    return dict(gain=float(e.sum()/count.sum()), group_95=np.quantile(boots,(.025,.975)).tolist(),
                per_seed=(numerator.sum(1)/count.sum()).tolist(), groups=len(count), bytes=int(count.sum()))


def aggregate(result):
    answer={}
    for age in AGES:
        by_source={}
        for source in SOURCES:
            counts=result["ordinary",SEEDS[0],age,source][...,3]
            menu={}
            for dose_i,dose in enumerate(DOSES):
                by_slice={}
                for slice_i,slice_name in enumerate(SLICES):
                    count=counts[:,dose_i,slice_i]
                    arm_values={}
                    cell={}
                    for a in ARMS:
                        v=np.stack([result[a,s,age,source][:,dose_i,slice_i,:3] for s in SEEDS])
                        arm_values[a]=v
                        aggregate=v.mean(0).sum(0)/count.sum()
                        cell[a]=dict(nll=float(aggregate[0]),byte_perplexity=float(np.exp(aggregate[0])),
                                     mean_tv=float(aggregate[1]),average_gate=float(aggregate[2]))
                    cell["grouped_gain_over_flat"]=interval(arm_values["flat"][...,0]-arm_values["grouped"][...,0],count)
                    cell["grouped_minus_ordinary_loss"]=interval(arm_values["grouped"][...,0]-arm_values["ordinary"][...,0],count)
                    clean=np.stack([result["flat",s,age,source][:,0,slice_i,0] for s in SEEDS])
                    cell["flat_copy_penalty"]=interval(arm_values["flat"][...,0]-clean,count)
                    by_slice[slice_name]=cell
                menu[str(dose)]=by_slice
            by_source[source]=menu
        answer[str(age)]=by_source
    return answer


def decide(report):
    pg=report[str(AGES[-1])]["pg19"]
    robustness=pg["16"]["conflict"]["grouped_gain_over_flat"]
    clean=pg["1"]["all"]["grouped_minus_ordinary_loss"]
    return dict(passes=(robustness["gain"]>=.005 and robustness["group_95"][0]>0
                        and sum(x>0 for x in robustness["per_seed"])>=2
                        and clean["gain"]<=.01 and clean["group_95"][1]<=.01),
                robustness=robustness,clean=clean)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    data,groups,receipt=load(args.scores)
    report=aggregate(data)
    doc=dict(held=report,primary=decide(report),seal=receipt,
             groups={k:len(v) for k,v in groups.items()},
             source={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(args.scores.glob("*.safe.json"))})
    with args.output.open("x") as out:
        json.dump(doc,out,sort_keys=True,indent=2,allow_nan=False)
        out.write("\n")

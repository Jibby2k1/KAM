"""Evaluate the preregistered absolute and mechanistic contrast adaptation effects."""
import argparse
import json
from pathlib import Path

import numpy as np

from aggregate import paired
from train import SEEDS,sha,write
from train_contrast import ARMS,PANELS,READS

STRATA=("all","support","joint_correct","different_record_only")
DIFFS={
    "contrast_over_frozen":("contrast_selected_retained","frozen_retained"),
    "contrast_over_retained":("contrast_selected_retained","retained_selected_retained"),
    "contrast_over_independent":("contrast_selected_retained","independent_selected_retained"),
    "contrast_final_over_frozen":("contrast_final_retained","frozen_retained"),
    "contrast_final_over_retained":("contrast_final_retained","retained_final_retained"),
    "contrast_final_over_independent":("contrast_final_retained","independent_final_retained"),
    "proper_retained_over_frozen":("retained_selected_retained","frozen_retained"),
    "proper_independent_over_frozen":("independent_selected_retained","frozen_retained"),
    "local_harm":("frozen_plain","contrast_selected_plain"),
    "final_local_harm":("frozen_plain","contrast_final_plain"),
    "contrast_read_gap":("contrast_selected_retained","contrast_selected_independent"),
    "final_read_gap":("contrast_final_retained","contrast_final_independent"),
    "initial_read_gap":("frozen_retained","frozen_independent"),
}


def diffs(data,new,ref):
    return data[ref].astype(np.float64)-data[new]


def panel(cells,mask,values):
    _,idx=np.unique(cells[0]["groups"][mask],return_inverse=True)
    count=np.bincount(idx)
    return count,np.stack([np.bincount(idx,weights=v[mask],minlength=len(count)) for v in values])


def summary(domains):
    def report(fn,k):
        rows=[]
        for data in domains:
            size=len(data[0]["groups"])
            mask=np.ones(size,bool) if k=="all" else data[0][k]
            rows.append(panel(data,mask,[fn(item) for item in data]))
        return paired(rows)
    output={key:{k:report(lambda item:diffs(item,new,old),k) for k in STRATA}
            for key,(new,old) in DIFFS.items()}
    for chosen in ("selected","final"):
        def separation(data):
            return (diffs(data,f"contrast_{chosen}_retained",f"contrast_{chosen}_independent")
                    -diffs(data,"frozen_retained","frozen_independent"))
        output[f"{chosen}_read_gap_increment"]={k:report(separation,k) for k in STRATA}
    scores={}
    tags=("frozen",*(f"{a}_{x}" for a in ARMS for x in ("selected","final")))
    for tag in tags:
        for read in READS:
            key=f"{tag}_{read}"
            per_seed=[float(np.concatenate([d[i][key] for d in domains]).mean(dtype=np.float64))
                      for i in range(len(SEEDS))]
            scores[key]={"nll":per_seed,"perplexity":float(np.exp(np.mean(per_seed)))}
    return {"contrasts":output,"scores":scores}


def collect(root):
    source=root/"held-source.json"
    filehash=sha(source)
    seals={str(s):sha(root/f"seed-{s}/seal.json") for s in SEEDS}
    held={}
    for name in PANELS:
        results=[]
        for seed in SEEDS:
            folder=root/f"seed-{seed}"
            receipt=json.loads((folder/"held.json").read_text())
            file=folder/f"held-{name}.npz"
            if receipt["source"]!=filehash or receipt["seals"]!=seals or sha(file)!=receipt["domains"][name]["sha256"]:
                raise ValueError("held predictions differ from the frozen capture")
            with np.load(file) as saved:
                data=dict(saved)
            if len(data["groups"])!=receipt["domains"][name]["targets"]:
                raise ValueError("changed held denominator")
            if results:
                for key in ("groups",*STRATA[1:]):
                    np.testing.assert_array_equal(data[key],results[0][key])
                for k in READS:
                    np.testing.assert_array_equal(data[f"frozen_{k}"],results[0][f"frozen_{k}"])
            results.append(data)
        held[name]=results
    report={name:summary([x]) for name,x in held.items()}
    report["books"]=summary([held["machiavelli"],held["nietzsche"]])
    decisions={}
    for name in ("england","books"):
        d=report[name]["contrasts"]
        res={}
        for comparison in ("contrast_over_frozen","contrast_over_retained","contrast_over_independent"):
            v=d[comparison]["all"]
            res[comparison]=v["gain"]>=.001 and v["ci95"][0]>0 and min(v["by_seed"])>0
        res["local_harm"]=d["local_harm"]["all"]["ci95"][1]<=.0015
        decisions[name]=res
    write(root/"summary.json",{"panels":report,"decisions":decisions,"advance":all(all(x.values()) for x in decisions.values()),
                               "fit_seals":seals,"held_source":filehash})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    collect(p.parse_args().root)

"""Evaluate the frozen train/read crossing and effective adapter geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from adapt import AGES,ARMS,PANELS,READS
from adapter_fixture import BLOCKS
from aggregate import paired
from analyze_gate import G,ETA,readings,tape_distribution
from train import SEEDS,sha,write

TRAINED=("initial",*ARMS)
STRATA=("all","support","joint_correct","different_record_only")
CONTRASTS={
    "train_and_read":("retained_retained","independent_independent"),
    "train_at_retained_read":("retained_retained","independent_retained"),
    "train_at_independent_read":("retained_independent","independent_independent"),
    "train_vs_local_at_retained_read":("retained_retained","plain_retained"),
    "retained_training_local":("retained_plain","independent_plain"),
    "read_at_retained_training":("retained_retained","retained_independent"),
    "read_at_independent_training":("independent_retained","independent_independent"),
    "read_at_plain_training":("plain_retained","plain_independent"),
    "read_at_initial":("initial_retained","initial_independent"),
    "continuation_vs_fresh":("retained_retained","retained_fresh"),
    "retained_vs_initial_local":("retained_plain","initial_plain"),
    "plain_vs_initial_local":("plain_plain","initial_plain"),
    "retained_vs_initial_retained":("retained_retained","initial_retained"),
    "retained_vs_plain_standard":("retained_retained","plain_plain"),
}


def read_held(root,domain,source):
    matched=[]
    for s in SEEDS:
        base=root/f"seed-{s}"
        held=base/"held.json"
        seal={str(i):sha(root/f"seed-{i}/seal.json") for i in SEEDS}
        rec=json.loads(held.read_text())
        file=base/f"held-{domain}.npz"
        if rec["source"]!=source or rec["seals"]!=seal or sha(file)!=rec["domains"][domain]["sha256"]:
            raise ValueError("held outputs differ from frozen receipts")
        with np.load(file) as f:
            data=dict(f)
        assert len(data["groups"])==rec["domains"][domain]["targets"]
        if matched:
            for k in ("groups",*STRATA[1:]):
                np.testing.assert_array_equal(data[k],matched[0][k])
        matched.append(data)
    for data in matched[1:]:
        for k in READS:
            np.testing.assert_array_equal(data[f"initial_{k}"],matched[0][f"initial_{k}"])
    return matched


def unit_effect(group,mask,values):
    _,index=np.unique(group[mask],return_inverse=True)
    n=np.bincount(index)
    effects=np.stack([np.bincount(index,weights=v[mask],minlength=len(n)) for v in values])
    return n,effects


def compare(members,tapes):
    parts={}
    for name,(new,ref) in CONTRASTS.items():
        subset={}
        for k in STRATA:
            observations=[]
            for cells in members:
                delta=[x[ref].astype(np.float64)-x[new] for x in cells]
                mask=np.ones(len(delta[0]),bool) if k=="all" else cells[0][k]
                observations.append(unit_effect(cells[0]["groups"],mask,delta))
            subset[k]=paired(observations)
        parts[name]=subset
    panel={}
    for key in ("current","previous","total","interaction"):
        groups=[]
        for data,tape in zip(members,tapes):
            values=[]
            for d in data:
                def local(arm):
                    return np.exp(-d[f"{arm}_plain"].reshape(-1,64).astype(np.float64))
                a=local("retained")
                b=local("independent")
                rb={}
                for u,x in ((0,b),(1,a)):
                    for v,y in ((0,b),(1,a)):
                        _,hard,_,_=readings(x,y,tape,G[0],ETA[0])
                        rb[u,v]=-np.log(hard).ravel()
                h,k,l,m=(rb[0,0],rb[0,1],rb[1,0],rb[1,1])
                ref_current=((h-l)+(k-m))/2
                ref_previous=((h-k)+(l-m))/2
                np.testing.assert_allclose(ref_current+ref_previous,h-m,atol=1e-12,rtol=0)
                np.testing.assert_allclose(m,d["retained_retained"],atol=5e-6,rtol=0)
                np.testing.assert_allclose(h,d["independent_retained"],atol=5e-6,rtol=0)
                values.append({"current":ref_current,"previous":ref_previous,
                               "total":h-m,"interaction":(h-l)-(k-m)}[key])
            groups.append(unit_effect(data[0]["groups"],np.ones(len(values[0]),bool),values))
        panel[key]=paired(groups)
    fmt={}
    for arm in TRAINED:
        for read in READS:
            key=f"{arm}_{read}"
            nll=[float(np.concatenate([d[i][key] for d in members]).mean(dtype=np.float64)) for i in range(len(SEEDS))]
            fmt[key]={"nll":nll,"perplexity":float(np.exp(np.mean(nll)))}
    return {"contrasts":parts,"scores":fmt,"local_split":panel}


def project_pair(left,right,block):
    prefix=f"transformer.h.{block}.attn.c_proj."
    a,b=(left[prefix+k+".weight"].numpy().astype(np.float64) for k in ("left","right"))
    x,y=(right[prefix+k+".weight"].numpy().astype(np.float64) for k in ("left","right"))
    paired_inner=np.trace((b.T@y)@(x@a.T))
    norm=lambda r,u:np.sqrt(max(0.,np.trace((r.T@r)@(u@u.T))))
    bnorm,ynorm=norm(b,a),norm(y,x)
    if min(bnorm,ynorm)==0:
        return None
    return float(paired_inner/(bnorm*ynorm))


def adapter_cross(root,seals):
    result={}
    for seed,seal in seals.items():
        folder=root/f"seed-{seed}"
        result[seed]={}
        for step in AGES:
            tensors={}
            for arm in ARMS:
                file=folder/f"{arm}-{step}.pt"
                if sha(file)!=seal["arms"][arm]["checkpoints"][str(step)]["sha256"]:
                    raise ValueError("changed geometry checkpoint")
                tensors[arm]=torch.load(file,map_location="cpu",weights_only=True)
            result[seed][str(step)]={
                f"{a}_{b}":{str(idx):project_pair(tensors[a],tensors[b],idx) for idx in BLOCKS}
                for a,b in (("retained","independent"),("retained","plain"),("independent","plain"))}
    return result


def summarize(root):
    src=root/"held-source.json"
    receipt=json.loads(src.read_text())
    decks={}
    learned={}
    for name in PANELS:
        p=root/f"{name}.npz"
        if sha(p)!=receipt["domains"][name]["sha256"]:
            raise ValueError("held tape differs from lock")
        with np.load(p) as d:
            decks[name]=tape_distribution(d)
        learned[name]=read_held(root,name,sha(src))
    panels={k:compare([v],[decks[k]]) for k,v in learned.items()}
    panels["nonfiction"]=compare([learned["vanloon"],learned["washington"]],
                                  [decks["vanloon"],decks["washington"]])
    decisions={}
    for label in ("england","nonfiction"):
        decisions[label]={}
        for contrast in ("train_and_read","train_at_retained_read"):
            v=panels[label]["contrasts"][contrast]["all"]
            decisions[label][contrast]=v["gain"]>=.001 and v["ci95"][0]>0 and min(v["by_seed"])>0
    seals={str(seed):json.loads((root/f"seed-{seed}/seal.json").read_text()) for seed in SEEDS}
    write(root/"summary.json",{"panels":panels,"decisions":decisions,
                              "advance":all(all(v.values()) for v in decisions.values()),
                              "geometry_cross":adapter_cross(root,seals),
                              "fit_seals":{str(s):sha(root/f"seed-{s}/seal.json") for s in SEEDS},
                              "held_source":sha(src)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    summarize(a.root)

"""Fit once and evaluate native and targeted mention-binding interventions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from binding_core import bootstrap, choose, cutoff, fit_head, stage_hash

ARMS=("raw","year","joint","independent","oracle")


def read(data, weights, arm, override=None):
    x=data["x"] if override is None else override
    s=x[...,0]*weights[0]+x[...,3]*weights[3]
    t=x[...,1:3]@weights[1:3]
    indices=[]; scores=[]
    if arm=="raw":
        s=data["raw"]
        t=np.zeros_like(s)
    if arm=="year":
        s=np.zeros_like(s)
        t=x[...,1]+x[...,2]
    for c in (0,1):
        mask=data["valid"]&(data["options"]==c)
        if arm=="oracle":
            mask=mask&data["oracle"]
        joint=np.where(mask,s+t,-1e4)
        winning=joint.argmax(axis=1)
        score=joint[np.arange(len(winning)),winning]
        if arm=="independent":
            sm=np.where(mask,s,-1e4).max(axis=1)
            tm=np.where(mask,t,-1e4).max(axis=1)
            score=np.where(mask.any(axis=1),sm+tm,-1e4)
        scores.append(score)
        indices.append(winning)
    return np.column_stack(scores),np.column_stack(indices)


def freeze(root):
    train,dev=(np.load(root/f"{name}.npz") for name in ("train","dev"))
    weights,fit=fit_head(train)
    seal={"weights":weights.tolist(),"fit":fit,
          "hashes":{name:stage_hash(root,name) for name in ("train","dev")},
          "cutoffs":{arm:cutoff(read(dev,weights,arm)[0],dev) for arm in ARMS}}
    (root/"seal.json").write_text(json.dumps(seal,indent=2,sort_keys=True)+"\n")


def summarize(data, pred, address, selected):
    pred=pred.reshape(-1,2)[selected]
    chosen=np.clip(pred,0,1)
    actual=np.broadcast_to([0,1],pred.shape)
    accept=pred!=2
    gold=data["gold"].reshape(len(selected),2,-1)[selected]
    selected_address=address.reshape(-1,2,2)[selected]
    index=np.take_along_axis(selected_address,chosen[...,None],axis=-1)
    correct=np.take_along_axis(gold,index,axis=-1)[...,0]&accept
    ok=pred==actual
    return {"pairs":len(pred),"both_correct":int(ok.all(axis=1).sum()),
            "right_values":int(ok.sum()),"accepted":int(accept.sum()),
            "wrong_values":int((accept&~ok).sum()),"right_spans":int(correct.sum()),
            "same_value_both_dates":int(((pred[:,0]==pred[:,1])&accept[:,0]).sum())}


def changed_features(data, is_sham):
    x=np.array(data["x"])
    pairs=data["sham" if is_sham else "swaps"]
    alignment=data["valid"].reshape(len(pairs),2,-1).all(axis=1)
    eligible=(
        (pairs[:,0]>=0)&np.take_along_axis(alignment,pairs.clip(min=0),axis=1).all(axis=1)
    )
    if is_sham:
        targeted=data["swaps"]
        eligible &= (targeted[:,0]>=0)&np.take_along_axis(alignment,targeted.clip(min=0),axis=1).all(axis=1)
    for i in np.flatnonzero(eligible):
        a,b=pairs[i]
        j=slice(2*i,2*i+2)
        # Preserve the complete date-feature vector as a unit.
        x[j,a,1:3],x[j,b,1:3]=x[j,b,1:3].copy(),x[j,a,1:3].copy()
    return x,eligible


def held(root):
    seal=root/"seal.json"
    receipt=json.loads(seal.read_text())
    for split,hash_value in receipt["hashes"].items():
        if stage_hash(root,split)!=hash_value:
            raise ValueError("fit seal is no longer valid")
    data=np.load(root/"test.npz")
    articles=data["articles"]
    broad=np.ones(len(articles),dtype=bool)
    miss=data["enriched"]
    weights=np.array(receipt["weights"])
    output={"seal":hashlib.sha256(seal.read_bytes()).hexdigest(),
            "fit":receipt,"native":{},"comparisons":{},"interventions":{}}
    fit_results={};right={}
    for arm in (*ARMS,"independent_shared_cutoff"):
        src="independent" if arm=="independent_shared_cutoff" else arm
        raw,address=read(data,weights,src)
        th=receipt["cutoffs"]["joint" if arm=="independent_shared_cutoff" else arm]
        pred=choose(raw,th)
        result={name:summarize(data,pred,address,select)
                for name,select in (("all",broad),("enriched",miss))}
        fit_results[arm]=(raw,pred,address)
        output["native"][arm]=result
        right[arm]=(pred.reshape(-1,2)==[0,1]).all(axis=1).astype(float)
    for key in ("raw","year","independent","independent_shared_cutoff","oracle"):
        dif=right["joint"]-right[key]
        output["comparisons"][key]={tag:bootstrap(articles[sel],dif[sel])
                                    for tag,sel in (("all",broad),("enriched",miss))}
    native_joint=fit_results["joint"][1]
    independent_scores=fit_results["independent_shared_cutoff"][0]
    for mode in ("target","sham"):
        changed,eligible=changed_features(data,mode=="sham")
        scores,address=read(data,weights,"joint",changed)
        neg_control,_=read(data,weights,"independent",changed)
        queried=eligible.repeat(2)
        if not np.array_equal(independent_scores[queried],neg_control[queried]):
            raise ValueError("independent pooling violates its permutation invariant")
        pred=choose(scores,receipt["cutoffs"]["joint"])
        actual=data["meta"][:,1]
        dif=((native_joint==actual).astype(float)-(pred==actual).astype(float)).reshape(-1,2).mean(axis=1)
        output["interventions"][mode]={
            "eligible":int(eligible.sum()),"independent_exact_invariance":True,
            "changed_joint_reads":int(((native_joint!=pred)&queried).sum()),
            "joint_correct_native_minus_edit":bootstrap(articles[eligible],dif[eligible]),
            "joint_edit":summarize(data,pred,address,eligible)}
        if mode=="target":
            target_effect=dif
        else:
            output["interventions"]["matched_target_minus_sham"]=bootstrap(
                articles[eligible],(target_effect-dif)[eligible])
    joint=output["native"]["joint"]["enriched"]
    independent=output["native"]["independent"]["enriched"]
    comp=output["comparisons"]["independent"]["enriched"]
    output["advance"]=(comp["mean"]>=0.05 and comp["ci95"][0]>0
                       and joint["wrong_values"]<=independent["wrong_values"])
    full=fit_results["joint"][0]
    independent=fit_results["independent"][0]
    uplift=independent-full
    if np.min(uplift)<-1e-10:
        raise ValueError("pooled scores violated the joint upper bound")
    output["native_uplift_geometry"]={
        "fraction_noncommuting":float(np.any(uplift>1e-10,axis=1).mean()),
        "independent_changes_with_joint_cutoff":int((fit_results["independent_shared_cutoff"][1]!=native_joint).sum()),
        "quantiles_option1_minus_option0":np.quantile(uplift[:,1]-uplift[:,0],[0,.05,.5,.95,1]).tolist(),
    }
    (root/"results.json").write_text(json.dumps(output,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("what",choices=("fit","held"))
    p.add_argument("root",type=Path)
    a=p.parse_args()
    if a.what=="fit":
        if (a.root/"test.npz").exists():
            raise ValueError("held tensors exist at the fitting location")
        freeze(a.root)
    else:
        held(a.root)

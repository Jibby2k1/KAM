"""Score sealed learned state proposals across domains and causal shams."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from learn_capture import load_model
from learn_fit import (ARMS,BASES,WRITE_BATCH,alternative_targets,load,projected_target,
                       weights_tensor,with_model,x_fields)
from prepare import sha_file
from readout import BOUND,SEEDS,read,write
from state_score import intervals


FAMILIES=("nonlinear","ridge")
ROLES=("web","temporal")
PRIMARY="pca/nonlinear/ordered"


def signature(root,previous):
    roles=("train","validation",*ROLES)
    receipts={r:read(root/"features"/f"{r}.json") for r in roles}
    ba=read(root/"basis.json")
    assert ba["sha256"]==sha_file(root/"basis.npz")
    with np.load(root/"basis.npz",allow_pickle=False) as z:
        identical_random=hashlib.sha256(z["random"].tobytes()).hexdigest()
    assert identical_random==read(previous/"features"/"train.json")["basis"]
    assert receipts["train"]["copy"]==sha_file(previous/"SEALED.json")
    capture=sha_file(root/"learn_capture.py")
    assert all(r["basis"]==ba["sha256"] and r["checkpoint"]==ba["checkpoint"] for r in receipts.values())
    assert all(r["capture"]==capture and r["copy"]==receipts["train"]["copy"] for r in receipts.values())
    protocol=sha_file(root/"PROTOCOL.md")
    manifest=sha_file(root/"basis.json")
    features={r:sha_file(root/"features"/f"{r}.json") for r in roles}
    selected={}
    for b in BASES:
        for seed in SEEDS:
            key=f"{b}-{seed}"
            path=root/"fits"/f"{key}.json"
            f=read(path)
            assert f["seed"]==seed and f["basis"]==b and f["basis_receipt"]==manifest
            assert f["train"]==features["train"] and f["validation"]==features["validation"]
            assert f["protocol"]==protocol
            selected[key]=sha_file(path)
    return dict(fits=selected,features=features,basis=manifest,protocol=protocol, code=sha_file(Path(__file__)))


def proposals(d,fits):
    pred={}
    geom={}
    for basis in BASES:
        truth=d[basis+"_target"]
        truth_energy=truth.square().mean()
        for fam in FAMILIES:
            for arm in ARMS:
                name="/".join((basis,fam,arm))
                seed_fit=fits[basis]["arms"][arm]
                params=seed_fit["selected"][fam]
                norm=weights_tensor(seed_fit["standard"])
                edits=("base","same_token","reverse") if name==PRIMARY else ("base",)
                for mode in edits:
                    x=(x_fields(d,basis,arm,mode)-norm["mean"])/norm["std"]
                    dy=with_model(x,params["fit"])*norm["target_scale"]
                    pred[f"{name}/{mode}"]=params["scale"]*dy
                    if mode!="base":
                        continue
                    difference=dy-truth
                    geom[name]=dict(skill=float(1-difference.square().mean()/truth_energy),
                        cosine=float((truth*dy).sum()/((truth.square().sum()*dy.square().sum()).sqrt().clamp_min(1e-12))),
                        predicted_energy=float(dy.square().mean()/truth_energy),scale=params["scale"],
                        checkpoint=params["name"])
    return pred,geom


@torch.inference_mode()
def predict_deltas(d,dec,lifts,fits,seed):
    pred,geom=proposals(d,fits)
    obs={k:[] for k in pred}
    obs.update({k:[] for k in ("primary/uniform","primary/surplus","local")})
    base_drift=0.
    for i in torch.arange(len(d["local"]),device="cuda").split(WRITE_BATCH):
        lp=linear(d["short"][i],dec).log_softmax(-1)
        floor=(1-BOUND)*lp.exp()
        y=d["y"][i,None]
        ref=lp.gather(-1,y).squeeze(-1)
        drift=float((ref-d["local"][i]).abs().max())
        assert drift<=1e-4
        base_drift=max(base_drift,drift)
        obs["local"].append(-ref.cpu().numpy())
        for name,delta in pred.items():
            basis=name.split("/")[0]
            prop=(lp+linear(delta[i],lifts[basis])).softmax(-1)
            q=projected_target(floor,prop,y)
            obs[name].append(-q.log().cpu().numpy())
            if name==PRIMARY+"/base":
                for key,v in zip(("primary/uniform","primary/surplus"),alternative_targets(floor,prop,y),strict=True):
                    obs[key].append(-v.log().cpu().numpy())
    result={k:np.concatenate(v) for k,v in obs.items()}
    for name in ("full","fixed_copy"):
        result[name]=-d[name].cpu().numpy()
    result["adaptive"]=-d[f"copy_{seed}"].cpu().numpy()
    return result,geom,base_drift


@torch.inference_mode()
def panel(d,dec,lifts,all_fits):
    hit=d["hit"].cpu().numpy()
    replace=d["sham_weight"].cpu().numpy()
    groups,uid=np.unique(d["group"],return_inverse=True)
    count=len(groups)
    rng=np.random.default_rng(867521)
    draws=rng.multinomial(count,np.full(count,1/count),size=10000).astype(np.float64)
    seed_draws=rng.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=len(draws))
    obs={}
    geometry={}
    drifts=[]
    for seed in SEEDS:
        pred,geom,drift=predict_deltas(d,dec,lifts,all_fits[seed],seed)
        drifts.append(drift)
        geometry[str(seed)]=geom
        for key,loss in pred.items():
            obs.setdefault(key,[]).append(loss)
    obs={k:np.asarray(rows) for k,rows in obs.items()}
    main=obs[PRIMARY+"/base"]
    controls={
        "adaptive":obs["adaptive"],"local":obs["local"],"query":obs["pca/nonlinear/query/base"],
        "identity":obs["pca/nonlinear/identity/base"],"mean":obs["pca/nonlinear/mean/base"],
        "uniform":obs["primary/uniform"],"surplus":obs["primary/surplus"],
        "random":obs["random/nonlinear/ordered/base"],"same_token":obs[PRIMARY+"/same_token"],
        "reverse":obs[PRIMARY+"/reverse"],"ridge":obs["pca/ridge/ordered/base"],
    }
    masks={"all":np.ones_like(hit),"hit":hit,"miss":~hit}
    causal_masks={**masks,"replaceable":replace>0}
    summary={k:{name:float(a[:,m].mean()) for name,m in masks.items()} for k,a in obs.items()}
    checks={k:{name:intervals(uid,draws,seed_draws,a-main,m)
              for name,m in (causal_masks if k=="same_token" else masks).items()}
            for k,a in controls.items()}
    return dict(targets=len(hit),groups=count,hit=float(hit.mean()),sham_coverage=float((replace>0).mean()),
                mean_replaced_weight=float(replace.mean()),loss=summary,delta=checks,teacher_geometry=geometry,
                max_logprob_recompute_error=max(drifts))


def decisions(result):
    gains=result["delta"]
    def passes(m,margin):
        return m["mean"]>=margin and m["ci"][0]>0 and sum(v>0 for v in m["per_seed"])>=2
    gates={k:passes(gains[k]["all"],.002) for k in ("adaptive","query","identity")}
    gates["miss"]=passes(gains["local"]["miss"],.002)
    gates["donor"]=passes(gains["same_token"]["replaceable"],0.)
    return gates


def run(prior,root,role,out):
    mod,_=load_model(prior)
    dec=mod.get_output_embeddings().weight.float()
    del mod
    with np.load(root/"basis.npz",allow_pickle=False) as z:
        lifts={basis:dec@torch.as_tensor(z[basis],device="cuda") for basis in BASES}
    fits={seed:{basis:read(root/"fits"/f"{basis}-{seed}.json") for basis in BASES} for seed in SEEDS}
    scored=panel(load(root,role),dec,lifts,fits)
    gates=decisions(scored)
    write(out,dict(role=role,seal=sha_file(root/"SEALED.json"),panel=scored,decisions=gates,advance=all(gates.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("prior",type=Path)
    p.add_argument("previous",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("mode",choices=("seal",*ROLES))
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    auth=signature(a.root,a.previous)
    seal=a.root/"SEALED.json"
    if a.mode=="seal":
        assert not seal.exists()
        write(seal,auth)
    else:
        assert read(seal)==auth
        run(a.prior,a.root,a.mode,a.root/f"{a.mode}-result.json")

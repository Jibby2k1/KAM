"""Compare objective changes on opened domains before a fresh transfer decision."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from learn_capture import load_model
from learn_fit import WRITE_BATCH,load,projected_target,weights_tensor,with_model,x_fields
from learn_score import signature
from prepare import sha_file
from readout import BOUND,SEEDS,read,write
from state_score import intervals


ARMS=("query","identity","ordered")


def delta(d,arm,row,fit,kind):
    normal=weights_tensor(row["standard"])
    x=(x_fields(d,"pca",arm,kind)-normal["mean"])/normal["std"]
    estimate=with_model(x,fit["fit"])*normal["target_scale"]
    return estimate*fit["scale"]


@torch.inference_mode()
def score(d,dec,lift,old,new):
    groups,inv=np.unique(d["group"],return_inverse=True)
    n=len(groups)
    rng=np.random.default_rng(608618)
    boot=rng.multinomial(n,np.full(n,1/n),size=10000).astype(np.float64)
    st=rng.multinomial(3,np.full(3,1/3),size=len(boot))
    mask=d["hit"].cpu().numpy()
    swap=d["sham_weight"].cpu().numpy()>0
    loss={}
    for s in SEEDS:
        pred={}
        for arm in ARMS:
            mse=old[s]["arms"][arm]
            exact=new[s]["arms"][arm]
            pred["mse/"+arm]=delta(d,arm,mse,mse["selected"]["nonlinear"],"base")
            pred["output/"+arm]=delta(d,arm,exact,exact["selected"],"base")
            if arm=="ordered":
                pred["output/donor"]=delta(d,arm,exact,exact["selected"],"same_token")
        obs={k:[] for k in pred}
        obs["local"]=[]
        for idx in torch.arange(len(mask),device="cuda").split(WRITE_BATCH):
            lp=linear(d["short"][idx],dec).log_softmax(-1)
            floor=(1-BOUND)*lp.exp()
            y=d["y"][idx,None]
            obs["local"].append(-lp.gather(-1,y).squeeze(-1).cpu().numpy())
            for name,z in pred.items():
                r=(lp+linear(z[idx],lift)).softmax(-1)
                obs[name].append(-projected_target(floor,r,y).log().cpu().numpy())
        for k,v in obs.items():
            loss.setdefault(k,[]).append(np.concatenate(v))
        loss.setdefault("adaptive",[]).append(-d[f"copy_{s}"].cpu().numpy())
        loss.setdefault("full",[]).append(-d["full"].cpu().numpy())
    values={k:np.asarray(v) for k,v in loss.items()}
    primary=values["output/ordered"]
    controls=("local","adaptive","output/query","output/identity","mse/ordered","output/donor")
    masks={"all":np.ones_like(mask),"miss":~mask,"hit":mask}
    compare={}
    for c in controls:
        checks={"replaceable":swap} if c=="output/donor" else masks
        compare[c]={k:intervals(inv,boot,st,values[c]-primary,m) for k,m in checks.items()}
    return dict(groups=n,targets=len(mask),
        loss={k:{m:float(v[:,x].mean()) for m,x in masks.items()} for k,v in values.items()},compare=compare)


@torch.inference_mode()
def run(prior,previous,root):
    seal=read(root/"SEALED.json")
    assert signature(root,previous)==seal
    original={s:read(root/"fits"/f"pca-{s}.json") for s in SEEDS}
    path=root/"output_objective"
    fresh={}
    locks={}
    for s in SEEDS:
        f=path/"fits"/f"{s}.json"
        b=read(f)
        assert b["prior_fit"]==seal["fits"][f"pca-{s}"] and b["prior_seal"]==sha_file(root/"SEALED.json")
        assert b["teacher"]==sha_file(path/"train-moments.json") and b["protocol"]==sha_file(path/"PROTOCOL.md")
        fresh[s]=b
        locks[str(s)]=sha_file(f)
    model,_=load_model(prior)
    dec=model.get_output_embeddings().weight.float()
    del model
    with np.load(root/"basis.npz",allow_pickle=False) as z:
        lift=dec@torch.as_tensor(z["pca"],device="cuda")
    out={}
    for role in ("web","temporal"):
        out[role]=score(load(root,role),dec,lift,original,fresh)
    write(path/"opened-result.json",dict(panels=out,weights=locks))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("prior","previous","root"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.previous,a.root)

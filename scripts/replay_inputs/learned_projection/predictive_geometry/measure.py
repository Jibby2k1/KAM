"""Opened geometry of state reconstruction, directional utility and exact KL."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from learn_capture import load_model
from learn_fit import ARMS,load,weights_tensor,with_model,x_fields
from learn_score import signature
from prepare import TARGETS
from readout import SEEDS,read,write
from teacher.oracle import states


def metric(p,r,u,local,full,target):
    with torch.no_grad():
        pmean=(p*u).sum(-1)
        rmean=(r*u).sum(-1)
        first=rmean-pmean
        variance=(p*(u-pmean[...,None]).square()).sum(-1)
        log_norm=torch.logsumexp(local+u,dim=-1)
        actual=u.gather(-1,target[:,None]).squeeze(-1)-log_norm
        kl=rmean-log_norm
        return dict(first=first,variance=variance,second=first-.5*variance,
                    kl_gain=kl,target_gain=actual)


@torch.inference_mode()
def run(prior,previous,study,out):
    s=read(study/"SEALED.json")
    assert s==signature(study,previous)
    d=load(study,"validation")
    model,_=load_model(prior)
    dec=model.get_output_embeddings().weight.float()
    with np.load(study/"basis.npz",allow_pickle=False) as z:
        basis=torch.as_tensor(z["pca"],device="cuda")
    lift=dec@basis
    rng=np.random.default_rng(567018)
    with np.load(prior/"tape"/"validation.npz",allow_pickle=False) as z:
        idx=np.sort(rng.choice(len(z["tokens"]),size=64,replace=False))
        selected=z["tokens"][idx]
    ids=(idx[:,None]*TARGETS+np.arange(TARGETS)).flatten()
    ids=torch.as_tensor(ids,device="cuda")
    f={k:x[ids] for k,x in d.items() if k!="group"}
    params={seed:read(study/"fits"/f"pca-{seed}.json") for seed in SEEDS}
    delta={}
    for seed,vals in params.items():
        for arm in ARMS:
            a=vals["arms"][arm]
            n=weights_tensor(a["standard"])
            sel=a["selected"]["nonlinear"]
            v=(x_fields(f,"pca",arm)-n["mean"])/n["std"]
            direction=with_model(v,sel["fit"])*n["target_scale"]
            delta[f"{arm}/{seed}/unscaled"]=direction
            delta[f"{arm}/{seed}/selected"]=direction*sel["scale"]
    acc={}
    for i in range(0,len(selected),4):
        _,short,diff=states(model,selected[i:i+4])
        short,diff=short.flatten(0,1),diff.flatten(0,1)
        rows=slice(i*TARGETS,i*TARGETS+len(short))
        local=linear(short,dec).log_softmax(-1)
        full=linear(short+diff,dec).log_softmax(-1)
        p,r=local.exp(),full.exp()
        all_dir={k:linear(v[rows],lift) for k,v in delta.items()}
        all_dir.update(projected_oracle=linear(diff@basis,lift),full_oracle=linear(diff,dec))
        for name,u in all_dir.items():
            for k,val in metric(p,r,u,local,full,f["y"][rows]).items():
                acc.setdefault(name,{}).setdefault(k,[]).append(val.cpu().numpy())
    hit=f["hit"].cpu().numpy()
    scores={}
    for role in ("all","hit","miss"):
        mask={"all":np.ones_like(hit),"hit":hit,"miss":~hit}[role]
        scores[role]={k:{label:float(np.concatenate(v)[mask].astype(np.float64).mean()) for label,v in a.items()}
                      for k,a in acc.items()}
    write(out,dict(windows=len(selected),targets=len(ids),hits=int(hit.sum()),scores=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prior","previous","study","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.previous,a.study,a.out)

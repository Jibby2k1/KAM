"""Analyze floor-preserving writes using already-opened frozen teacher states."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear
from transformers import AutoModelForCausalLM

from prepare import TARGETS, sha_file
from readout import BOUND, read, write
from state_capture import RANK
from teacher.oracle import select, states


def redistribute(floor,dist):
    surplus=(dist-floor).clamp_min(0)
    return floor+BOUND*surplus/surplus.sum(-1,keepdim=True)


def project(floor,dist):
    lo=torch.full_like(dist[...,:1],BOUND)
    hi=torch.ones_like(lo)
    for _ in range(24):
        m=(lo+hi)*.5
        too_high=torch.maximum(m*dist,floor).sum(-1,keepdim=True)>1
        hi=torch.where(too_high,m,hi)
        lo=torch.where(too_high,lo,m)
    residual=(lo*dist-floor).clamp_min(0)
    return floor+BOUND*residual/residual.sum(-1,keepdim=True)


def kl(logp, logq):
    return (logp.exp()*(logp-logq)).sum(-1)


@torch.inference_mode()
def run(prior,study,out):
    model_lock=read(prior/"CHECKPOINT_LOCK.json")["files"]["model.safetensors"]["sha256"]
    assert sha_file(prior/"checkpoint"/"model.safetensors")==model_lock
    net=AutoModelForCausalLM.from_pretrained(prior/"checkpoint",local_files_only=True,
            dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    dec=net.get_output_embeddings().weight.float()
    train,_,_=select(prior,study,"train",689503)
    traces=[]
    for i in range(0,len(train),8):
        _,_,d=states(net,train[i:i+8])
        traces.append(d.reshape(-1,d.shape[-1]))
    matrix=torch.cat(traces)
    _,vec=torch.linalg.eigh(matrix.T@matrix)
    basis=vec[:,-RANK:]
    report={}
    for role in ("validation","fr"):
        tokens,addresses,groups=select(prior,study,role,690299)
        outcomes={}
        hits=[]
        for i in range(0,len(tokens),4):
            raw,base,state=states(net,tokens[i:i+4])
            loc,dep=torch.as_tensor(addresses[i:i+4].astype(np.int64),device="cuda").unbind(-1)
            batch=torch.arange(len(raw),device="cuda")[:,None,None]
            y=raw[:, -TARGETS:, None]
            hits.append(((raw[batch,loc]==y)&(dep>0)).any(-1).cpu().numpy().flatten())
            partial=state@basis@basis.T
            lg=linear(base,dec).log_softmax(-1)
            full=linear(base+state,dec).log_softmax(-1)
            floor=(1-BOUND)*lg.exp()
            scores={"base/nll":-lg.gather(-1,y).squeeze(-1),"full/nll":-full.gather(-1,y).squeeze(-1)}
            for label,lpr in (("pca",linear(base+partial,dec).log_softmax(-1)),("full",full)):
                proposal=lpr.exp()
                opts={"mix":floor+BOUND*proposal,
                      "surplus":redistribute(floor,proposal),"projection":project(floor,proposal)}
                divergences={}
                for method,dist in opts.items():
                    torch.testing.assert_close(dist.sum(-1),torch.ones_like(dist[...,0]),rtol=0,atol=2e-6)
                    assert torch.all(dist>=floor)
                    log_dist=dist.log()
                    divergences[method]=kl(lpr,log_dist)
                    pref=f"{label}/{method}/"
                    scores[pref+"nll"]=-log_dist.gather(-1,y).squeeze(-1)
                    scores[pref+"kl_full"]=kl(full,log_dist)
                    scores[pref+"kl_proposal"]=divergences[method]
                assert torch.all(divergences["projection"] <= divergences["mix"]+5e-6)
                assert torch.all(divergences["projection"] <= divergences["surplus"]+5e-6)
            for name,value in scores.items():
                outcomes.setdefault(name,[]).append(value.cpu().numpy().flatten().astype(np.float64))
        hit=np.concatenate(hits)
        row={}
        for key,select_mask in (("all",np.ones_like(hit)),("hit",hit),("miss",~hit)):
            row[key]={k:float(np.concatenate(v)[select_mask].mean()) for k,v in outcomes.items()}
        report[role]=dict(scores=row,targets=len(hit),groups=len(set(groups)),hit=float(hit.mean()))
    write(out,dict(max_per_outcome=.15,rank=RANK,checkpoint=model_lock,panels=report))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("prior","study","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.study,a.out)

"""Assess the effect of a fixed rank, a probability cap and a candidate menu."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from capture import LOCAL, logits
from prepare import TARGETS, WINDOW, sha_file
from readout import BOUND, read, write
from state_capture import MENU, RANK, source_paths


def select(prior, study, role, seed):
    tape, bank = source_paths(prior, study, role)
    f = tape/f"{role}.npz"
    g = bank/f"{role}.npy"
    assert sha_file(f)==read(tape/"receipt.json")["roles"][role]["sha256"]
    assert sha_file(g)==read(bank/"receipt.json")["roles"][role]["hash"]
    with np.load(f,allow_pickle=False) as d:
        domains=d["hosts"]
        rng=np.random.default_rng(seed)
        if role=="train":
            ix=np.sort(rng.choice(len(domains),size=128,replace=False))
        elif role=="fr":
            ix=np.sort(np.concatenate([rng.choice(np.flatnonzero(domains==g),size=16,replace=False)
                         for g in np.unique(domains)]))
        else:
            ix=np.arange(len(domains))
        return d["tokens"][ix],np.load(g,allow_pickle=False)[ix],domains[ix]


def states(net,tokens):
    raw=torch.as_tensor(tokens.astype(np.int64),device="cuda")
    small=logits(net,raw[:, -LOCAL-1:-1],WINDOW-LOCAL-1)[:, -TARGETS:].float()
    big=logits(net,raw[:, :-1],0)[:, -TARGETS:].float()
    return raw,small,big-small


def partitions(dec,raw,short,difference,bases,addresses):
    y=raw[:, -TARGETS:,None]
    loc,depth=torch.as_tensor(addresses.astype(np.int64),device="cuda").unbind(-1)
    b=torch.arange(len(raw),device="cuda")[:,None,None]
    value=raw[b,loc]
    valid=depth>0
    short_logit=F.linear(short,dec)
    lp=short_logit.log_softmax(-1)
    local=lp.gather(-1,y).squeeze(-1)
    menu=torch.cat((lp.topk(MENU,sorted=True).indices,value),-1)
    valid_menu=torch.cat((torch.ones_like(menu[...,:MENU],dtype=torch.bool),valid),-1)
    same=menu[...,None]==menu[...,None,:]
    before=torch.ones(menu.shape[-1],menu.shape[-1],device=raw.device,dtype=torch.bool).tril(-1)
    unique=valid_menu&~(same&before&valid_menu[...,None,:]).any(-1)
    gold=(menu==y)&unique
    hit=((value==y)&valid).any(-1)
    result=dict(local=-local,full=-F.linear(short+difference,dec).log_softmax(-1).gather(-1,y).squeeze(-1))
    energies={}
    for name,basis in bases.items():
        d=difference if basis is None else (difference@basis)@basis.T
        energies[name]=d.square().sum(-1)
        tilt=F.linear(short+d,dec)
        target=tilt.log_softmax(-1).gather(-1,y).squeeze(-1)
        subset=tilt.gather(-1,menu).masked_fill(~unique,-torch.inf).softmax(-1)
        target_menu=(subset*gold).sum(-1)
        result[name+"/dense"]=-target
        result[name+"/mix_dense"]=-((1-BOUND)*local.exp()+BOUND*target.exp()).log()
        result[name+"/mix_menu"]=-((1-BOUND)*local.exp()+BOUND*target_menu).log()
    return result,energies,hit,gold.any(-1)


@torch.inference_mode()
def run(prior,study,out):
    model=AutoModelForCausalLM.from_pretrained(prior/"checkpoint",local_files_only=True,
          dtype=torch.bfloat16,attn_implementation="sdpa").eval().cuda()
    digest=sha_file(prior/"checkpoint"/"model.safetensors")
    assert digest==read(prior/"CHECKPOINT_LOCK.json")["files"]["model.safetensors"]["sha256"]
    dec=model.get_output_embeddings().weight.float()
    train,_,_=select(prior,study,"train",689503)
    data=[]
    for i in range(0,len(train),8):
        _,_,d=states(model,train[i:i+8])
        data.append(d.reshape(-1,d.shape[-1]))
    matrix=torch.cat(data)
    eig,vec=torch.linalg.eigh(matrix.T@matrix)
    rand=np.linalg.qr(np.random.default_rng(389017).standard_normal((dec.shape[1],RANK)))[0]
    bases=dict(random=torch.as_tensor(rand,device="cuda",dtype=torch.float32),pca=vec[:,-RANK:],full=None)
    panels={}
    for role in ("validation","fr"):
        tokens,addresses,groups=select(prior,study,role,690299)
        losses={}
        energy={}
        hits=[]
        covered=[]
        for i in range(0,len(tokens),4):
            raw,short,diff=states(model,tokens[i:i+4])
            obs,en,hit,menu=partitions(dec,raw,short,diff,bases,addresses[i:i+4])
            hits.append(hit.flatten().cpu().numpy())
            covered.append(menu.flatten().cpu().numpy())
            for dest,new in ((losses,obs),(energy,en)):
                for k,v in new.items():
                    dest.setdefault(k,[]).append(v.flatten().cpu().numpy().astype(np.float64))
        hit=np.concatenate(hits)
        g=np.repeat(groups,TARGETS)
        uu,inv=np.unique(g,return_inverse=True)
        losses={k:np.concatenate(v) for k,v in losses.items()}
        assert np.array_equal(losses["full"],losses["full/dense"])
        panel=dict(groups=len(uu),targets=len(hit),hit=float(hit.mean()),menu=float(np.concatenate(covered).mean()),
           energy={k:float(np.concatenate(v).sum()/np.concatenate(energy["full"]).sum()) for k,v in energy.items()})
        strata={"all":np.ones_like(hit),"hit":hit,"miss":~hit}
        means={}
        for name,mask in strata.items():
            values={k:float(p[mask].mean()) for k,p in losses.items()}
            values["dense_gap"]=values["local"]-values["full"]
            values["recovery"]={k:(values["local"]-v)/values["dense_gap"] for k,v in values.items() if "/" in k}
            means[name]=values
        panel["loss"]=means
        panel["group_counts"]=np.bincount(inv).tolist()
        panel["group_deltas"]={k:(np.bincount(inv,weights=losses["local"]-v)/np.bincount(inv)).tolist()
                                for k,v in losses.items()}
        panels[role]=panel
    write(out,dict(checkpoint=digest,training_windows=len(train),rank=RANK,
           pca_energy_train=float(eig[-RANK:].sum()/eig.sum()),panels=panels))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("prior","study","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.study,a.out)

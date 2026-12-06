"""Score final paired continuations on independently locked sources."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from joint_factor_receiver import CAP,JointFactorReceiver
from fit_capacity import AGES as ORIGIN_STEPS, case_name, model as capacity_model
from train_joint_factor import ARMS, BATCH, SEEDS, STEPS, TARGETS, WIDTHS, origin
from prepare import WINDOW
from fit_address import read, sha, write


def mass_terms(p,lp,cache,target,cues,delta,mode):
    ids=cache["new"]
    pos=torch.arange(ids.shape[-1],device=ids.device)
    equal=ids[..., :, None]==ids[..., None, :]
    first=~(equal & (pos[:,None]>pos[None,:])).any(-1)
    g=cache["gate"].double()
    alpha=cache["old_alpha"].double()
    if mode=="origin":
        odds=torch.ones_like(g)
    else:
        odds=(2*torch.tanh(delta.squeeze(-1).double()/2)).exp()
    short_mass=(lp.gather(-1,ids).double().exp()*first).sum(-1)
    old_votes=cache["old_w"].double()*cache["valid"]
    cashed=(((ids[...,None]==cache["old"][...,None,:])*old_votes[...,None,:]).sum(-1)*first).sum(-1)
    lex_mass=(1-alpha)*short_mass+alpha*cashed
    if mode=="factorized":
        # Use the exact global support mass seen by the trained odds adjustment.
        base=cues[...,1].double()
        mass=base*odds/(1+base*(odds-1))
    else:
        next_gate=g*odds/(1+g*(odds-1))
        mass=(1-next_gate)*lex_mass+next_gate*((1-CAP)*short_mass+CAP)
    hit=(ids==target[...,None]).any(-1)
    prob=torch.where(hit,mass,1-mass).clamp_min(1e-12)
    actual=p.double().clamp_min(1e-30)
    assert bool((actual<=prob+3e-6).all())
    member=-prob.log()
    conditional=-(actual/prob).log()
    return member,conditional,hit


@torch.inference_mode()
def run(parent,root,role,width,seed):
    study=root/"joint_holdout"
    trainlock=root/"JOINT_TRAIN_SEAL.json"
    seal=read(trainlock)
    assert seal["protocol"]==sha(root/"JOINT_FACTOR_PROTOCOL.md")
    tape,bank=study/"tape",study/"bank"
    tr,br=read(tape/"receipt.json"),read(bank/"receipt.json")
    assert tr["source_scope"]==sha(study/"SOURCE.md") and br["tape"]==sha(tape/"receipt.json")
    src,ad=tape/f"{role}.npz",bank/f"{role}.npy"
    assert sha(src)==tr["roles"][role]["sha256"] and sha(ad)==br["roles"][role]["hash"]
    with np.load(src,allow_pickle=False) as rows:
        raw,groups=rows["tokens"],rows["hosts"]
    addresses=np.load(ad,mmap_mode="r")
    assert len(raw)==len(addresses) and len(set(groups))==tr["roles"][role]["groups"]
    device=torch.device("cuda")
    scores=defaultdict(dict)
    saved={}
    for mode in (*ARMS,"origin"):
        model,_,state=origin(parent,width,seed,device,training=True)
        readout=JointFactorReceiver("mixture" if mode=="origin" else mode).to(device).eval()
        if mode!="origin":
            key=f"{width}-{seed}-{mode}"
            rec=root/"joint_train"/key/"receipt.json"
            assert seal["runs"][key]["origin"]==sha(state) and seal["runs"][key]["receipt"]==sha(rec)
            pt=root/"joint_train"/key/f"step-{STEPS[-1]}.pt"
            assert seal["runs"][key]["final"]==sha(pt)
            saved[mode]=sha(pt)
            weights=torch.load(pt,map_location="cpu",weights_only=True)
            model.load_state_dict(weights["decoder"])
            readout.load_state_dict(weights["receiver"])
        else:
            saved[mode]=sha(state)
        model.eval()
        call={}
        def stash(_,args,out):
            call.update(cues=args[0], delta=out)
        hook=readout.set_correction.register_forward_hook(stash)
        result=defaultdict(lambda:defaultdict(float))
        for i in range(0,len(raw),BATCH):
            x=torch.from_numpy(raw[i:i+BATCH].astype(np.int64)).to(device)
            b=torch.from_numpy(addresses[i:i+BATCH].astype(np.int64)).to(device)
            t=x[:,-TARGETS:]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                lp,info=model(x,b)
                p,_=readout(lp,info,t)
            member,conditional,hit=mass_terms(p,lp,info,t,call["cues"],call["delta"],mode)
            candidate=x[:,None,1:-1].expand(-1,TARGETS,-1)
            pos=torch.arange(1,WINDOW-1,device=device)
            current=torch.arange(WINDOW-TARGETS,WINDOW,device=device)
            support=((candidate==t[...,None])&(pos<current[:,None])).any(-1)
            old=((info["old"]==t[...,None])&info["valid"]).any(-1)
            eligible=support&~old
            target_lp=lp.gather(-1,t[...,None]).squeeze(-1)
            names=("n","nll","membership","conditional","hit","eligible","recovered","body")
            val=(torch.ones_like(p),-p.double().log(),member,conditional,hit,eligible,
                 hit&eligible,-target_lp)
            panel=torch.stack([v.double().sum(-1) for v in val],-1).cpu().numpy()
            for gid,row in zip(groups[i:i+BATCH],panel,strict=True):
                for name,v in zip(names,row,strict=True):
                    result[gid][name]+=float(v)
        hook.remove()
        assert sum(x["n"] for x in result.values())==tr["roles"][role]["targets"]
        scores[mode]=result
    old=parent/"capacity_scale"
    name=case_name(width,"wide",seed)
    fit=old/"runs"/f"{name}.json"
    assert read(old/"SEALED.json")["fits"][name]==sha(fit)
    state=old/"runs"/f"{name}-{ORIGIN_STEPS[-1]}.pt"
    assert sha(state)==read(fit)["age_marks"][str(ORIGIN_STEPS[-1])]["sha256"]
    wide=capacity_model("wide",width,seed).to(device).eval()
    wide.load_state_dict(torch.load(state,map_location="cpu",weights_only=True))
    result=defaultdict(lambda:defaultdict(float))
    for i in range(0,len(raw),BATCH):
        x=torch.from_numpy(raw[i:i+BATCH].astype(np.int64)).to(device)
        t=x[:,-TARGETS:]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lp,_=wide(x,None)
        values=-lp.gather(-1,t[...,None]).squeeze(-1).double().sum(-1).cpu().numpy()
        for gid,v in zip(groups[i:i+BATCH],values,strict=True):
            result[gid]["n"]+=TARGETS
            result[gid]["nll"]+=float(v)
    assert sum(x["n"] for x in result.values())==tr["roles"][role]["targets"]
    scores["wide_reference"]=result
    saved["wide_reference"]=sha(state)
    output=study/"scores"
    output.mkdir(exist_ok=True)
    path=output/f"{role}-{width}-{seed}.json"
    assert not path.exists()
    write(path,dict(width=width,seed=seed,role=role,seal=sha(trainlock),tape=sha(src),bank=sha(ad),
                    scoring=sha(Path(__file__)),targets=tr["roles"][role]["targets"],
                    groups=tr["roles"][role]["groups"],checkpoint=saved,scores=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parent",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("role",choices=("web","policy"))
    p.add_argument("width",type=int,choices=WIDTHS)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.parent,a.root,a.role,a.width,a.seed)

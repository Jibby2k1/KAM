"""Run only the frozen successor policies on exact shared target groups."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from complement_model import Decoder,target_loss
from policy import MODES
from prepare import TARGETS,WINDOW,sha_file
from centered.dev import STATS,selector
from score_address import ARMS,COLUMNS,STEP,aggregate,checkpoint
from score_joint import intervene
from train import SEEDS,inputs,read,write

DEVICE=torch.device("cuda")


def load(root,stage,seed,arm):
    x=read(root/"runs"/f"{seed}-{arm}.json")
    path=root/"runs"/f"{seed}-{arm}-{x['selected']}.pt"
    assert x["ages"][x["selected"]]["sha256"]==sha_file(path)
    assert sha_file(root/"runs"/f"{seed}-{arm}.json")==stage["fits"][f"{seed}-{arm}"]
    net=Decoder(arm,seed).to(DEVICE).eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def centered_scores(net, source, stage, directions):
    center,shams=directions
    cache=selector(net.memory,center,DEVICE)
    plan=[("dot",0.,False,center)]
    for mode in MODES:
        coeff=stage["slopes"][mode]
        rate=mode=="selection_rating"
        plan.append((mode,coeff,rate,center))
        plan.extend((f"{mode}/sham_{i}",coeff,rate,x) for i,x in enumerate(shams))
    obs={name:{} for name,*_ in plan}
    raw,bank,groups=source
    for i in range(0,len(raw),4):
        x,b=raw[i:i+4].long(),bank[i:i+4].long()
        y=x[:,-TARGETS:]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            seq=net.embed(x[:,-257:-1])+net.position[WINDOW-257:WINDOW-1]
            states=net.norm(net.decoder(seq)[:,-TARGETS:])
            lp=F.linear(states,net.embed.weight).float().log_softmax(-1)
            orig=net.memory(x,net.embed,states,lp,b,"dot")
            for name,coef,rate,direction in plan:
                cache.slope,cache.center_rating=coef,rate
                cache.center.copy_(direction)
                f=cache(x,net.embed,states,lp,b,"dot") if coef else orig
                loss,_,lex,novel=target_loss(lp,f,y)
                fixed=target_loss(lp,dict(f,gate=orig["gate"]),y)[0] if coef else loss
                edit,weighted=intervene(f,lp,y)
                hit=(f["new"]==y[...,None]).any(-1)
                row=torch.stack((torch.ones_like(loss),loss,fixed,lex,hit,novel,f["gate"],edit,weighted),-1)
                for g,v in zip(groups[i:i+4],row.double().sum(1).cpu().numpy(),strict=True):
                    obs[name].setdefault(str(g),np.zeros(len(STATS)))[:]+=v
    return {name:{g:r.tolist() for g,r in sorted(groups.items())} for name,groups in obs.items()}


def run(root,prior,mode,seed,arm):
    stage=root/"next_transfer"
    seal_path=stage/"SEALED.json"
    locked=read(seal_path)
    reg=stage/"transfer"
    rec=read(reg/"tape"/"receipt.json")
    assert sha_file(reg/"tape"/"receipt.json")==locked["tape"]
    assert sha_file(reg/"bank"/"receipt.json")==locked["bank"]
    for key in ("book","fr"):
        assert sha_file(reg/"tape"/f"{key}.npz")==rec["roles"][key]["sha256"]
    if mode=="centered":
        assert locked["centered"]["positive"]
        prior_seal=root/"SEALED.json"
        assert sha_file(prior_seal)==locked["parent"]
        if arm=="wider_lexical":
            net=load(root,read(prior_seal),seed,arm)
            run_score=lambda z: aggregate(net,z)
            columns=COLUMNS
        else:
            fit=root/"centered"/"dev"/f"{seed}.json"
            assert sha_file(fit)==locked["centered"]["dev"][str(seed)]
            data=read(fit)
            tensors=tuple(torch.tensor(data[key],device=DEVICE) for key in ("center","sham"))
            net=load(root,read(prior_seal),seed,"dot")
            run_score=lambda z: centered_scores(net,z,locked["centered"],tensors)
            columns=STATS
    else:
        assert locked["auxiliary"]["positive"] and arm in ARMS
        aux=root/"auxiliary"/"SEALED.json"
        assert sha_file(aux)==locked["aux_parent"]
        p=checkpoint(root,seed,arm)
        assert sha_file(p)==read(aux)["fits"][f"{seed}-{arm}"]["checkpoint"]
        net=Decoder("dot",seed).to(DEVICE).eval()
        net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
        run_score=lambda z: aggregate(net,z)
        columns=COLUMNS
    result={role:run_score(inputs(reg/"tape",reg/"bank",role,DEVICE)) for role in ("book","fr")}
    folder=stage/"scores"/mode
    folder.mkdir(parents=True,exist_ok=True)
    write(folder/f"{seed}-{arm}.json",dict(seed=seed,arm=arm,mode=mode,seal=sha_file(seal_path),
            step=STEP,columns=columns,roles=result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("mode",choices=("centered","auxiliary"))
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("arm",choices=("dot","wider_lexical","positive","sham"))
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.mode,a.seed,a.arm)

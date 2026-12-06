"""Analyze gained and lost correct values at the original candidate budget."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from complement_model import Decoder,target_loss
from dev import selector,split
from prepare import TARGETS,WINDOW,sha_file
from score_joint import signature
from train import SEEDS,inputs,read,write

STRATA=("neither","baseline_only","centered_only","both")
COLUMNS=("count","baseline_loss","centered_loss","fixed_gate_loss","baseline_correct_vote",
         "centered_correct_vote","decoder_true_probability","baseline_gate","centered_gate")


@torch.inference_mode()
def paired_scores(net,cache,probe):
    raw,bank,groups=probe
    out={}
    for i in range(0,len(raw),4):
        x,b=raw[i:i+4].long(),bank[i:i+4].long()
        y=x[:,-TARGETS:]
        with torch.autocast(x.device.type,dtype=torch.bfloat16):
            sequence=net.embed(x[:,-257:-1])+net.position[WINDOW-257:WINDOW-1]
            states=net.norm(net.decoder(sequence)[:,-TARGETS:])
            lp=F.linear(states,net.embed.weight).float().log_softmax(-1)
            ref=net.memory(x,net.embed,states,lp,b,"dot")
            altered=cache(x,net.embed,states,lp,b,"dot")
            original=target_loss(lp,ref,y)[0]
            centered=target_loss(lp,altered,y)[0]
            fixed=target_loss(lp,dict(altered,gate=ref["gate"]),y)[0]
        hit0=ref["new"]==y[...,None]
        hit1=altered["new"]==y[...,None]
        class_num=hit0.any(-1).long()+2*hit1.any(-1).long()
        native=lp.gather(-1,y[...,None]).squeeze(-1).exp()
        stats=torch.stack((torch.ones_like(native),original,centered,fixed,
           (ref["new_w"]*hit0).sum(-1),(altered["new_w"]*hit1).sum(-1),native,ref["gate"],altered["gate"]),-1).double()
        strata=F.one_hot(class_num,len(STRATA)).transpose(1,2).double()@stats
        for group,table in zip(groups[i:i+4],strata.cpu().numpy(),strict=True):
            assert str(group) not in out
            out[str(group)]=table.tolist()
    return out


def run(root,prior,seed):
    old=root/"SEALED.json"
    assert signature(root,prior)==read(old)
    stage=root/"centered"
    ref=read(stage/"dev"/f"{seed}.json")
    assert ref["seal"]==sha_file(old) and ref["protocol"]==sha_file(stage/"PROTOCOL.md")
    dev=read(root/"runs"/f"{seed}-dot.json")
    age=dev["selected"]
    checkpoint=root/"runs"/f"{seed}-dot-{age}.pt"
    assert sha_file(checkpoint)==dev["ages"][age]["sha256"]
    device=torch.device("cuda")
    model=Decoder("dot",seed).to(device).eval()
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    means,probe=split(inputs(prior/"tape",prior/"bank","validation",device))
    assert list(map(str,means[2]))==ref["mean_groups"] and list(map(str,probe[2]))==ref["dev_groups"]
    cache=selector(model.memory,torch.tensor(ref["center"],device=device),device)
    cache.slope=1.
    scores=paired_scores(model,cache,probe)
    assert set(scores)==set(ref["dev_groups"])
    total=np.array(list(scores.values())).sum((0,1))
    given=np.array(list(ref["results"]["dot"].values())).sum(0)
    changed=np.array(list(ref["results"]["mean/selection/1.0"].values())).sum(0)
    for actual,expected in ((total[1],given[1]),(total[2],changed[1]),(total[3],changed[2])):
        assert abs(actual-expected)/total[0]<=.00001,(actual,expected,total[0])
    out=stage/"mechanism"
    out.mkdir(exist_ok=True)
    write(out/f"{seed}.json",dict(seed=seed,strata=STRATA,columns=COLUMNS,roles=scores,
         seal=sha_file(old),dev=sha_file(stage/"dev"/f"{seed}.json"),
         protocol=sha_file(stage/"MECHANISM.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.seed)

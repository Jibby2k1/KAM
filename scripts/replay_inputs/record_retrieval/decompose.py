"""Validate exact paired logit accounting on learned held checkpoints."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from larger import panel as nine_panel
from model import ARMS
from panel import FAR, WIDTH, digest, make
from run import AGES, SEEDS, build, parsed, write


@torch.inference_mode()
def analyze(net,data):
    keys, queries, values, answers, gold, _=data
    forced=net.forced(torch.tensor([0,1],device=keys.device)).double()
    raw=(forced[:,1]-forced[:,0])
    center=raw.mean()
    direction=(raw[1]-raw[0])/2
    held=[]
    for k,q,v,y,g in zip(*(x.split(2048) for x in (keys,queries,values,answers,gold)),strict=True):
        logits,scores=net(k,q,v)
        sign=(2*y-1).double()
        masses=scores.softmax(-1).double()
        label_mass=(masses*(v==y[:,None])).sum(-1)
        actual=sign*(logits[:,1].double()-logits[:,0].double())
        recovered=sign*center+direction*(2*label_mass-1)
        assert (actual-recovered).abs().max()<2e-5
        paired_mass=label_mass.reshape(-1,2)
        assert (paired_mass[:,0]-paired_mass[:,1]).abs().max()<1e-7
        strict_both=(actual.reshape(-1,2)>0).all(-1)
        predicted=(direction*(2*paired_mass[:,0]-1))>center.abs()
        near_cutoff=(actual.reshape(-1,2).abs()<=2e-5).any(-1)
        assert not ((strict_both!=predicted)&~near_cutoff).any()
        tops=(scores.argmax(-1)==g).reshape(-1,2)[:,0]
        held.append((paired_mass[:,0].cpu(),strict_both.cpu(),tops.cpu(),near_cutoff.cpu(),
                     (actual-recovered).abs().max().item()))
    total=torch.cat([r[0] for r in held])
    exact=torch.cat([r[1] for r in held])
    tops=torch.cat([r[2] for r in held])
    close=torch.cat([r[3] for r in held])
    return {"center":float(center),"value_direction":float(direction),
            "mean_correct_label_mass":float(total.mean()),
            "strict_both":float(exact.double().mean()),
            "address_correct_but_not_strict":float((tops&~exact).double().mean()),
            "bias_limited_despite_signed_signal":float(((direction.cpu()*(2*total-1)>0)&~exact).double().mean()),
            "pairs_with_a_logit_near_cutoff":int(close.sum()),
            "max_abs_reconstruction_error":max(row[-1] for row in held),
            "correct_mass_threshold_if_positive":float((1+center.abs()/direction)/2) if direction>0 else None}


def run(root,seed):
    device=torch.device("cuda")
    cases={str(w):make(np.random.default_rng(812787+i),512,w,"test",True)
           for i,w in enumerate((WIDTH,FAR))}
    cases["9x128"]=nine_panel()
    out={"panels":{name:digest(v) for name,v in cases.items()}, "arms":{}}
    data={name:parsed(v,device) for name,v in cases.items()}
    own=root/"rows"/str(seed)
    fit=json.loads((own/"fit.safe.json").read_text())
    held=json.loads((own/"held.safe.json").read_text())
    assert held["panels"]==out["panels"]
    for arm in ARMS:
        net=build(seed,arm).to(device).eval()
        observations={}
        for age in AGES:
            state=torch.load(own/f"{arm}-{age}.pt",map_location="cpu",weights_only=True)
            assert (state["seed"],state["arm"],state["step"],state["train_sha256"])==(
                seed,arm,age,fit["seals"]["train"])
            net.load_state_dict(state["weights"])
            observations[age]={key:analyze(net,val) for key,val in data.items()}
        out["arms"][arm]=observations
    write(root/f"decompose-{seed}.safe.json",out)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.root,a.seed)

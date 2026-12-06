"""Cross frozen bodies, votes and gate mechanisms and fit scalar on dev."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from native_model import Native,choose_bank
from native_tape import TARGETS,sha,write
from native_train import SEEDS,data

MODES=("fixed","product")
LIMIT=.95


def make_models(root,seed,device,seal):
    models={}
    for mode in MODES:
        fit=root/f"fit-{seed}-{mode}.json"
        assert sha(fit)==seal["fit"][fit.name]
        f=json.loads(fit.read_text())
        ckpt=root/f"{seed}-{mode}-1024.pt"
        assert sha(ckpt)==f["trace"]["1024"]["sha256"]
        models[mode]=Native(mode,seed).to(device).eval()
        models[mode].load_state_dict(torch.load(ckpt,weights_only=True,map_location=device))
    return models


@torch.inference_mode()
def capture(models,ds):
    x,b,docs=ds
    data={}
    for raw,bank in zip(x.split(48),b.split(48),strict=True):
        raw,bank=raw.long(),bank.long()
        labels=raw[:,-TARGETS:]
        v,age,depth=choose_bank(raw,bank,"fixed")
        gold=(v==labels.unsqueeze(-1))&(depth>0)
        with torch.autocast(raw.device.type,enabled=raw.is_cuda,dtype=torch.bfloat16):
            for body in MODES:
                logits=models[body].body(raw[:,-129:-1])
                p=logits.gather(-1,labels.unsqueeze(-1)).squeeze(-1).exp()
                a, gate=models["product"].memory(logits,v,age,depth)
                fixed, orig=models["fixed"].memory(logits,v,age,depth)
                for vote,w in (("fixed",fixed),("product",a)):
                    cache=(w*gold).sum(-1)
                    row=torch.stack((p,cache,orig,gate),dim=-1).cpu().numpy()
                    data.setdefault(f"{body}/{vote}",[]).append(row)
    return {k:np.vstack(v).astype(float) for k,v in data.items()},docs.cpu().numpy()


def tune(v):
    p,c,active,_=np.moveaxis(v,-1,0)
    diff=(p-c)[active>0]
    p=p[active>0]
    # Project the root of the monotone derivative onto the interval.
    def slope(g):
        return float(np.mean(diff/(p-g*diff)))
    if slope(0)>=0:
        return 0.
    if slope(LIMIT)<=0:
        return LIMIT
    lo,hi=0.,LIMIT
    for _ in range(48):
        g=(lo+hi)/2
        if slope(g)>0:
            hi=g
        else:
            lo=g
    return (lo+hi)/2


def score(v,groups,scalar):
    p,c,constant,product=np.moveaxis(v,-1,0)
    gates=np.stack((constant,scalar*(constant>0),product),axis=-1)
    loss=-np.log(p[:,:,None]+gates*(c-p)[:,:,None])
    result={}
    for g in np.unique(groups):
        sel=groups==g
        result[str(int(g))]=[int(p[sel].size),*loss[sel].sum(axis=(0,1)).tolist()]
    return result


def run(tape,transfer,fits,out,seed,device):
    qual=fits/"QUALIFIED.json"
    seal=json.loads(qual.read_text())
    assert seal["tape"]==sha(tape/"receipt.json")
    assert seal["tape"]==json.loads((transfer/"receipt.json").read_text())["original"]
    models=make_models(fits,seed,device,seal)
    dev,_=data(tape,"validation",device)
    rows,doc=capture(models,dev)
    choice={name:tune(z) for name,z in rows.items()}
    frozen=out/f"gate-choice-{seed}.json"
    write(frozen,dict(seed=seed,selected=choice,valid={k:score(v,doc,choice[k]) for k,v in rows.items()},
                      qualification=sha(qual),protocol=sha(Path(__file__).with_name("GATE_AUDIT_PROTOCOL.md"))))
    summaries={}
    for source,role,root in (("WikiText","test",tape),("Senate","crec",transfer),("Gutenberg","book",transfer)):
        inp,digest=data(root,role,device)
        rows,doc=capture(models,inp)
        summaries[source]=dict(groups={k:score(v,doc,choice[k]) for k,v in rows.items()},tape=digest)
    write(out/f"gate-audit-{seed}.json",dict(seed=seed,final=summaries,dev=sha(frozen),qualification=sha(qual),
                   columns=("targets","original_constant","tuned_scalar","learned_gate")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("tape","transfer","fits","output"):
        p.add_argument(name,type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    run(a.tape,a.transfer,a.fits,a.output,a.seed,torch.device(a.device))

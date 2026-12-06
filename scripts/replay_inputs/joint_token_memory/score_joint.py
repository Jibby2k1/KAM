"""Seal matched pretraining exposures and score opened natural cohorts."""
import argparse
from pathlib import Path

import numpy as np
import torch

from complement_model import ARMS,LIMIT,Decoder,target_loss
from joint_train import AGES,BATCH
from prepare import TARGETS,sha_file
from train import SEEDS,inputs,read,vocab_bytes,write


ROLES=("test","book","fr")


def signature(root,old):
    protocol=sha_file(root/"PROTOCOL.md")
    expected=sha_file(old/"tape"/"receipt.json")
    bank=sha_file(old/"bank"/"receipt.json")
    seal=dict(protocol=protocol,train=expected,bank=bank,scorer=sha_file(Path(__file__)),
         transfer=sha_file(old/"transfer_tape"/"receipt.json"),
         transfer_bank=sha_file(old/"transfer_bank"/"receipt.json"),fits={})
    for seed in SEEDS:
        seen=set()
        for arm in ARMS:
            p=root/"runs"/f"{seed}-{arm}.json"
            x=read(p)
            assert x["seed"]==seed and x["arm"]==arm
            assert x["protocol"]==protocol and x["tape"]==expected and x["bank"]==bank
            seen.add((x["initial"],x["exposure_sha256"],x["parameters"]))
            for step in (str(AGES[-1]),x["selected"]):
                assert sha_file(root/"runs"/f"{seed}-{arm}-{step}.pt")==x["ages"][step]["sha256"]
                assert x["ages"][step]["exposures"]==int(step)*BATCH*TARGETS
            seal["fits"][f"{seed}-{arm}"]=sha_file(p)
        assert len(seen)==1
    return seal


def intervene(r,lp,y):
    p=lp.gather(-1,y[...,None]).squeeze(-1).double().exp()
    lexical=(r["old"]==y[...,None])&r["valid"]
    value=r["new"]
    right=value==y[...,None]
    wrong=~right
    at=wrong.long().argmax(-1,keepdim=True)
    recipient=value.gather(-1,at)
    sham=wrong&(value!=recipient)
    vote=r["new_w"].double()
    old=r["old_alpha"].double()
    gate=r["gate"].double()
    q0=(1-old)*p+old*(r["old_w"].double()*lexical).sum(-1)
    m0=(vote*right).sum(-1)
    m1=(vote*sham).sum(-1)
    delta=torch.minimum(m0,m1)
    template=torch.zeros_like(vote).scatter_(-1,at,delta[...,None])

    def edited(donor,total,restore=False):
        move=vote*donor*(delta/total.clamp_min(1e-100))[...,None]
        rest=move if restore else template
        updated=vote-move+rest
        torch.testing.assert_close(updated.sum(-1),vote.sum(-1),rtol=0,atol=1e-14)
        mass=(updated*right).sum(-1)
        return (1-gate)*q0+gate*((1-LIMIT)*p+LIMIT*mass)
    cut=edited(right,m0)
    control=edited(sham,m1)
    restore=edited(right,m0,True)
    torch.testing.assert_close(control,restore,rtol=0,atol=1e-14)
    return delta>0,control.log()-cut.log()


@torch.inference_mode()
def aggregate(net,source,bytes_):
    tokens,bank,hosts=source
    accum={}
    for i in range(0,len(tokens),BATCH):
        x,keys=tokens[i:i+BATCH].long(),bank[i:i+BATCH].long()
        y=x[:,-TARGETS:]
        with torch.autocast("cuda",dtype=torch.bfloat16):
            lp,r=net(x,keys)
            loss,local,lex,novel=target_loss(lp,r,y)
        positive=r["new"]==y[...,None]
        coverage=positive.any(-1)
        active,effect=intervene(r,lp,y)
        values=torch.stack((torch.ones_like(loss),bytes_[y],loss,local,lex,coverage,novel,
             torch.where(novel,loss,0.),torch.where(novel,lex,0.),r["gate"],active,effect),-1)
        values=values.double().sum(1).cpu().numpy()
        for host,v in zip(hosts[i:i+BATCH],values,strict=True):
            accum.setdefault(str(host),np.zeros_like(v))[:]+=v
    return {k:v.tolist() for k,v in sorted(accum.items())}


def run(root,prior,seed,arm):
    p=root/"runs"/f"{seed}-{arm}.json"
    report=read(p)
    device=torch.device("cuda")
    bytes_=vocab_bytes(prior/"tokenizer.json",device)
    result={}
    for step in sorted({str(AGES[-1]),report["selected"]},key=int):
        model=Decoder(arm,seed).to(device)
        path=root/"runs"/f"{seed}-{arm}-{step}.pt"
        assert sha_file(path)==report["ages"][step]["sha256"]
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        model.eval()
        result[step]={}
        for role in ROLES:
            pre="" if role=="test" else "transfer_"
            result[step][role]=aggregate(model,inputs(prior/(pre+"tape"),prior/(pre+"bank"),role,device),bytes_)
    path=root/"opened"
    path.mkdir(exist_ok=True)
    write(path/f"{seed}-{arm}.json",dict(seed=seed,arm=arm,result=result,final=str(AGES[-1]),
           selected=report["selected"],columns=("targets","bytes","loss","cropped","lexical","cover","novel",
          "novel_loss","novel_lexical","geo_mass","edit_targets","edit_delta"),seal=sha_file(root/"SEALED.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","prior"):
        p.add_argument(k,type=Path)
    p.add_argument("mode",choices=("seal","opened"))
    p.add_argument("seed",nargs="?",type=int,choices=SEEDS)
    p.add_argument("arm",nargs="?",choices=ARMS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    lock=a.root/"SEALED.json"
    value=signature(a.root,a.prior)
    if a.mode=="seal":
        assert not lock.exists()
        write(lock,value)
    else:
        assert read(lock)==value
        run(a.root,a.prior,a.seed,a.arm)

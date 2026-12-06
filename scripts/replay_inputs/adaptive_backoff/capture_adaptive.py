"""Capture prefix-only features and separate next-token scoring for adaptive backoff."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from score_cross import pinned_model
from train import NAMES, read, sha, write

PROTOCOL="2aec973e20506876440550e0f4ca98fe0681800b1b5afd5f03bf251d98f27881"
FRESH=.03324692364810315
RETAIN=.316037864240066
CAP=.25
HELD=("fomc","bronte","wells")
N_FEATURES=8


def weights(age,depth):
    support=depth>0
    score=.75*depth-.40*torch.log1p(age/8.)
    return torch.softmax(score.masked_fill(~support,-10000.),-1)*support


def teacher_optimum(ratio,mass,support):
    initial=(mass*ratio).sum(-1)
    low=torch.zeros_like(initial)
    high=torch.full_like(initial,CAP)
    for _ in range(32):
        mid=.5*(low+high)
        derivative=(mass*ratio/(1+mid[...,None]*ratio)).sum(-1)
        above=derivative>0
        low=torch.where(above,mid,low)
        high=torch.where(above,high,mid)
    return initial,torch.where(support&(initial>0),.5*(low+high),0.)


def features(logits,seen_previous,first,second,age,depth):
    """Only previously observed IDs are used in the routing features."""
    normal=torch.logsumexp(logits,-1)
    logp=logits-normal[...,None]
    ent=-(logp.exp()*logp).sum(-1)
    top=logits.topk(2,dim=-1).values
    margin=top[...,0]-top[...,1]
    w=weights(age,depth).double()
    fresh_gate=FRESH*(depth>0).any(-1).double()
    old,w_now=w[:,:-1],w[:,1:]
    previous_hit=first[:,:-1]==seen_previous[...,None]
    matched=(old*previous_hit).sum(-1)
    support=matched>0
    prev=torch.gather(logp[:,:-1],-1,seen_previous[...,None]).squeeze(-1).double().exp()
    oldg=fresh_gate[:,:-1]
    posterior=oldg*matched/((1-oldg)*prev+oldg*matched)
    extra=RETAIN*posterior
    successors=second[:,:-1].long()
    same=successors[...,None]==successors[...,None,:]
    previous_valid=depth[:,:-1]>0
    triangle=torch.tril(torch.ones_like(same[0,0]),diagonal=-1)
    unique=previous_valid&~(same&triangle&previous_valid[...,None,:]).any(-1)
    ind=(same*old[...,None,:]).sum(-1)
    conditional=(same*(old*previous_hit)[...,None,:]).sum(-1)/torch.where(support,matched,1.)[...,None]
    successor_d=torch.gather(logp[:,1:],-1,successors).double().exp()
    successor_c=((successors[...,None]==first[:,1:,:,None].transpose(-1,-2))*w_now[...,None,:]).sum(-1)
    fg=fresh_gate[:,1:,None]
    successor_f=(1-fg)*successor_d+fg*successor_c
    r=(1-extra[...,None])*successor_f+extra[...,None]*conditional
    i=(1-extra[...,None])*successor_f+extra[...,None]*ind
    ratio_delta=(i-r)/r
    slope,beta=teacher_optimum(ratio_delta,unique*successor_d,support)
    tv=.5*((conditional-ind).abs()*unique).sum(-1)
    pad=lambda z:F.pad(z,(1,0))
    packed=torch.stack((ent.double(), margin.double(),pad(posterior),pad(matched),pad(tv),pad(unique.sum(-1).double()),
                        pad(slope.sign()*slope.abs().log1p()),pad(beta)),dim=-1)
    return packed,{"logp":logp,"posterior":posterior,"support":support,"previous_hit":previous_hit,
                   "weights":w,"fresh_gate":fresh_gate,"matched":matched,"proxy_beta":pad(beta),"slope":pad(slope)}


def grade(targets,first,second,data):
    local=torch.gather(data["logp"],-1,targets[...,None]).squeeze(-1).double().exp()
    w=data["weights"]
    fresh_gate=data["fresh_gate"]
    fresh=(1-fresh_gate)*local+fresh_gate*(w*(first==targets[...,None])).sum(-1)
    old=w[:,:-1]
    hit=second[:,:-1]==targets[:,1:,None]
    a=(old*hit).sum(-1)
    j=(old*hit*data["previous_hit"]).sum(-1)
    conditional=j/torch.where(data["support"],data["matched"],1.)
    gate=RETAIN*data["posterior"]
    pad=lambda z:F.pad(z,(1,0))
    hard=(1-pad(gate))*fresh+pad(gate*conditional)
    ind=(1-pad(gate))*fresh+pad(gate*a)
    unsupported=~pad(data["support"])
    torch.testing.assert_close(hard[unsupported],fresh[unsupported],atol=0,rtol=0)
    torch.testing.assert_close(ind[unsupported],fresh[unsupported],atol=0,rtol=0)
    return {"hard":hard,"independent":ind,"fresh":fresh,"plain":local,"support":pad(data["support"]),
            "joint":pad(j)>0,"wrong":pad((j==0)&(a>0)&data["support"])}


def fixture():
    torch.manual_seed(912)
    logits=torch.randn(2,4,13)
    prev=torch.tensor([[3,4,4],[3,4,4]])
    first=torch.tensor([[[3,3,5],[4,4,0],[4,5,8],[2,5,7]]]*2)
    second=torch.tensor([[[8,8,7],[9,9,0],[6,8,7],[5,5,2]]]*2)
    depth=torch.full_like(first,2)
    age=torch.full_like(first,12)
    x,data=features(logits,prev,first,second,age,depth)
    seen=torch.cat((prev,torch.tensor([[2],[2]])),dim=1)
    updated=seen.clone()
    updated[:,-1]=12
    before=grade(seen,first,second,data)
    after=grade(updated,first,second,data)
    assert not torch.equal(before["plain"][:,-1],after["plain"][:,-1])
    y,_=features(logits,prev,first,second,age,depth)
    torch.testing.assert_close(x,y,atol=0,rtol=0)
    d=data["logp"][0,1].double().exp()
    observed=torch.arange(len(d))
    old=data["weights"][0,0]
    curr=data["weights"][0,1]
    fresh=(1-data["fresh_gate"][0,1])*d+data["fresh_gate"][0,1]*(curr*(observed[:,None]==first[0,1])).sum(-1)
    previous_hit=first[0,0]==prev[0,0]
    n=old*previous_hit/old[previous_hit].sum()
    same=observed[:,None]==second[0,0]
    g=RETAIN*data["posterior"][0,0]
    r=(1-g)*fresh+g*(same*n).sum(-1)
    i=(1-g)*fresh+g*(same*old).sum(-1)
    torch.testing.assert_close((d*(i-r)/r).sum(),data["slope"][0,1],atol=1e-12,rtol=1e-10)
    print("Duplicate-aware teacher slope matches full vocabulary. Proper loss changes under target edit, while routing features stay exact.")


@torch.inference_mode()
def capture(root, stage, device):
    lock=json.loads((root/"lock.json").read_text())
    source_path=root/"source-receipt.json"
    source=json.loads(source_path.read_text())
    if sha(root/"PROTOCOL.md")!=PROTOCOL or lock["protocol"]!=PROTOCOL or lock["source"]!=sha(source_path):
        raise ValueError("changed adaptive source or protocol")
    seal_hash=None
    if stage=="held":
        seal_path=root/"fit-seal.json"
        seal=json.loads(seal_path.read_text())
        if seal["lock"]!=sha(root/"lock.json") or seal["dev_receipt"]!=sha(root/"dev-capture.json"):
            raise ValueError("held scoring requires an unchanged dev seal")
        seal_hash=sha(seal_path)
    decoder=pinned_model(root,device)
    receipt={"lock":sha(root/"lock.json"),"code":sha(Path(__file__)),"fit_seal":seal_hash,"domains":{}}
    for label in (("dev",) if stage=="dev" else HELD):
        tape,groups=read(root,source,label)
        result={}
        for start in range(0,len(groups),8):
            sl=slice(start,start+8)
            win,first,second,age,depth=[torch.from_numpy(tape[n][sl]).to(device) for n in NAMES]
            prefix=win[:,:128].long()
            h=decoder.transformer(prefix,use_cache=False).last_hidden_state[:,64:]
            logits=decoder.lm_head(h).float()
            x,details=features(logits,prefix[:,65:],first,second,age,depth)
            score=grade(win[:,65:].long(),first,second,details)
            if start==0:
                changed=win[:,65:].long().clone()
                changed[:,-1]=(changed[:,-1]+7)%50257
                changed_score=grade(changed,first,second,details)
                assert (changed_score["plain"][:,-1]-score["plain"][:,-1]).abs().max()>0
                torch.testing.assert_close(x,features(logits,prefix[:,65:],first,second,age,depth)[0],rtol=0,atol=0)
            for key,val in {**score,"features":x,"teacher":details["proxy_beta"],"slope":details["slope"]}.items():
                result.setdefault(key,[]).append(val.cpu().numpy())
        out={k:np.concatenate(v).reshape((-1,N_FEATURES) if k=="features" else (-1,)) for k,v in result.items()}
        out["groups"]=np.repeat(groups,64)
        path=root/f"captured-{label}.npz"
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path,**out)
        receipt["domains"][label]={"sha256":sha(path),"targets":len(out["hard"])}
    write(root/f"{stage}-capture.json",receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fixture","dev","held"))
    p.add_argument("root",nargs="?",type=Path)
    p.add_argument("--device",default="cpu")
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.stage=="fixture":
        fixture()
    else:
        capture(a.root,a.stage,torch.device(a.device))

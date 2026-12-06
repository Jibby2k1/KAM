"""Split dot search scores into a frozen common prior and a query residual."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from complement_model import Decoder,HISTORY
from joint_train import AGES
from prepare import TARGETS,WINDOW,sha_file
from score_joint import signature
from train import SEEDS,inputs,read,write

COUNT = 32
COLUMNS = ("targets","hits","lexical_misses","new_hits","same_positions","near_tie","far_tie")


@torch.inference_mode()
def directions(model, raw):
    with torch.autocast("cpu",dtype=torch.bfloat16):
        sequence = model.embed(raw[:,-257:-1])+model.position[WINDOW-257:WINDOW-1]
        q = model.memory.query(model.norm(model.decoder(sequence)[:,-TARGETS:])).float()
        position = torch.arange(1,WINDOW-1)
        start = (position-HISTORY).clamp_min(0)
        prefix = F.pad(model.embed(raw[:,:-1]).float().cumsum(1),(0,0,1,0))
        k = model.memory.key((prefix[:,position]-prefix[:,start])/(position-start).float()[:,None]).float()
    return F.normalize(q,dim=-1), F.normalize(k,dim=-1)


def shortlist(score, mask, k):
    val, ids = score.masked_fill(~mask,-torch.inf).topk(k+1,dim=-1)
    return ids[...,:k], val[...,k-1]==val[...,k]


def extract(score, near, far):
    one, tie1 = shortlist(score, near, 16)
    two, tie2 = shortlist(score, far, 8)
    return torch.cat((one,two),dim=-1)+1,tie1,tie2


def score(model, source, mean, sham):
    raw, bank, groups = source
    t = torch.arange(WINDOW-TARGETS,WINDOW)[None,:,None]
    pos = torch.arange(1,WINDOW-1)[None,None,:]
    near, far = (t>pos)&(t-pos<=128), t-pos>128
    out, norm = {}, []
    for i in range(0,len(raw),4):
        tokens, keys = raw[i:i+4].long(), bank[i:i+4].long()
        q, k = directions(model,tokens)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            backend_full = torch.bmm(q,k.transpose(1,2)).double()
        q, k = q.double(), k.double()
        residual = q-mean
        norm.extend(torch.linalg.vector_norm(residual,dim=-1).flatten().tolist())
        # Form the exact additive diagnostic in float64 after BF16 projections.
        full = torch.bmm(q,k.transpose(1,2))
        shared = (k@mean)[:,None,:]
        local = torch.bmm(residual,k.transpose(1,2))
        torch.testing.assert_close(full,shared+local,rtol=0,atol=2e-14)
        ref, _, _ = extract(full, near, far)
        mechanisms = {"full":full, "backend_full":backend_full, "common":shared.expand_as(full), "residual":local}
        for z, vector in enumerate(sham):
            mechanisms[f"sham_{z}"] = full-(k@vector)[:,None,:]
        # Independent output mask sham moves selected positions inside the two
        # age categories by half the category size, preserving uniqueness.
        recent_start=t-128
        old_len=recent_start-1
        shifted = torch.where(ref<recent_start, 1+(ref-1+old_len//2)%old_len,
                              recent_start+(ref-recent_start+64)%128)
        attempts={name:extract(s,near,far) for name,s in mechanisms.items()}
        attempts["shift"]=(shifted,torch.zeros_like(ref[...,0],dtype=torch.bool),
                           torch.zeros_like(ref[...,0],dtype=torch.bool))
        yy = tokens[:,-TARGETS:,None]
        b = torch.arange(len(tokens))[:,None,None]
        where, depth = keys.unbind(-1)
        old=((tokens[b,where]==yy)&(depth>0)).any(-1)
        for name,(loc,a,c) in attempts.items():
            assert torch.all(loc<t)
            hits=(tokens[b,loc]==yy).any(-1)
            agree=(loc[...,None]==ref[...,None,:]).any(-1).sum(-1)
            v=torch.stack((torch.ones_like(agree),hits,~old,hits&~old,agree,a,c),-1)
            for group,z in zip(groups[i:i+4],v.sum(1).numpy(),strict=True):
                out.setdefault(name,{}).setdefault(str(group),np.zeros(len(COLUMNS)))[:] += z
    return {name:{k:v.tolist() for k,v in sorted(x.items())} for name,x in out.items()}, np.quantile(norm,[.1,.5,.9]).tolist()


def run(root, prior, seed):
    seal=root/"SEALED.json"
    assert signature(root,prior)==read(seal)
    net=Decoder("dot",seed).eval()
    desc=read(root/"runs"/f"{seed}-dot.json")
    age=str(AGES[-1])
    path=root/"runs"/f"{seed}-dot-{age}.pt"
    assert sha_file(path)==desc["ages"][age]["sha256"]
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    def select(role, choice):
        x = inputs(prior/"tape",prior/"bank",role,torch.device("cpu"))
        take = np.random.default_rng(choice).permutation(len(x[0]))[:COUNT]
        return tuple(z[take] for z in x)
    develop=select("validation",771221)
    test=select("test",625001)
    assert not set(develop[2]).intersection(test[2])
    with torch.inference_mode():
        mean = torch.cat([directions(net,develop[0][i:i+4].long())[0] for i in range(0,COUNT,4)]).mean((0,1))
    rng=torch.Generator().manual_seed(218721)
    sham=F.normalize(torch.randn((4,len(mean)),generator=rng),dim=-1)*mean.norm()
    data,norm=score(net,test,mean.double(),sham.double())
    path=root/"geometry"/"common"
    path.mkdir(exist_ok=True)
    write(path/f"{seed}.json",dict(seed=seed,arm="dot",mean_norm=mean.norm().item(),residual_norm_quantiles=norm,
         cols=COLUMNS,shots=data,seal=sha_file(seal),
         protocol=sha_file(root/"geometry"/"COMMON_DIRECTION_PROTOCOL.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.seed)

"""Audit fixed-record score geometry and representation motion across updates."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from complement_model import ARMS,HISTORY,Decoder
from joint_train import AGES
from prepare import TARGETS,WINDOW,sha_file
from score_joint import signature
from train import SEEDS,inputs,read,write


@torch.inference_mode()
def frame(net,raw,bank):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        seq=net.embed(raw[:,-257:-1])+net.position[WINDOW-257:WINDOW-1]
        states=net.norm(net.decoder(seq)[:,-TARGETS:])
        q=net.memory.query(states).float()
        starts,depth=bank.unbind(-1)
        active=depth>0
        t=torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)[None,:,None]
        assert torch.all(~active|((starts>0)&(starts<t)))
        previous=(starts-HISTORY).clamp_min(0)
        b=torch.arange(len(raw),device=raw.device)[:,None,None]
        prefixes=F.pad(net.embed(raw[:,:-1]).float().cumsum(1),(0,0,1,0))
        means=(prefixes[b,starts]-prefixes[b,previous])/(starts-previous).float().clamp_min(1)[...,None]
        k=net.memory.key(means).float()
        key_anchor=(torch.arange(WINDOW-TARGETS,WINDOW,device=raw.device)-160)
        all_rows=(prefixes[:,key_anchor]-prefixes[:,key_anchor-HISTORY])/HISTORY
        anchor=net.memory.key(all_rows).float()
        z=F.normalize(q,dim=-1)[...,None,:]
        cosine=(z*F.normalize(k,dim=-1)).sum(-1)
        si=(F.normalize(F.silu(q),dim=-1)[...,None,:]*F.normalize(F.silu(k),dim=-1)).sum(-1)
        sq=(F.normalize(q.square(),dim=-1)[...,None,:]*F.normalize(k.square(),dim=-1)).sum(-1)
        score={"dot":cosine,"silu":si,"product":cosine+.25*sq,"wider_lexical":cosine}[net.arm]
        values=raw[b,starts]
        lp=F.linear(states,net.embed.weight).float().log_softmax(-1)
        fitted=net.memory(raw,net.embed,states,lp,bank,net.arm)
    return dict(query=q,key=anchor,valid=active,cosine=cosine,score=score,
                gold=(values==raw[:,-TARGETS:,None])&active,age=t-starts,
                true_retrieved=(fitted["new"]==raw[:,-TARGETS:,None]).any(-1))


def centered(x):
    return x-x.mean(0,keepdims=True)


def cka(a,b):
    av=np.linalg.norm(a.T@a)
    bv=np.linalg.norm(b.T@b)
    uv=np.linalg.norm(a.T@b)**2
    return float(uv/max(1e-12,av*bv))


def summarize(q,k,anchor,samples):
    q,k=centered(q),centered(k)
    out={}
    for label,x in (("query",q),("key",k)):
        _,s,v=np.linalg.svd(x,full_matrices=False)
        variance=s**2
        a,b=samples
        whole=np.linalg.norm(x[a]-x[b],axis=1)
        small=x@v[:2].T
        approx=np.linalg.norm(small[a]-small[b],axis=1)
        out[label]=dict(dimension=float(variance.sum()**2/(variance@variance)),
            best_two_fraction=float(variance[:2].sum()/variance.sum()),
            distance_correlation=float(np.corrcoef(whole,approx)[0,1]),
            eig_fraction=(variance/variance.sum()).tolist(),
            cka_init=cka(anchor[label],x))
    return out


def mean_distance(z,gold,valid):
    wrong=~gold&valid
    eligible=gold.any(-1)&wrong.any(-1)
    score=(z*gold).sum(-1)/gold.sum(-1).clamp_min(1)-(z*wrong).sum(-1)/wrong.sum(-1).clamp_min(1)
    return int(eligible.sum()),float(score[eligible].sum())


@torch.inference_mode()
def trace(root,prior,seed,arm):
    lock=root/"SEALED.json"
    assert signature(root,prior)==read(lock)
    receipt=read(root/"runs"/f"{seed}-{arm}.json")
    source=inputs(prior/"tape",prior/"bank","test",torch.device("cuda"))
    take=np.random.default_rng(625001).permutation(len(source[0]))[:32]
    tokens,banks,hosts=[x[take] for x in source]
    net=Decoder(arm,seed).cuda().eval()
    report={}
    rng=np.random.default_rng(625071)
    n=len(tokens)*TARGETS
    indices=np.sort(rng.choice(n,size=768,replace=False))
    samples=rng.integers(len(indices),size=(2,4096))
    native=None
    for item in AGES:
        step=str(item)
        path=root/"runs"/f"{seed}-{arm}-{step}.pt"
        assert sha_file(path)==receipt["ages"][step]["sha256"]
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        features={}
        covered=[]
        margins={}
        for i in range(0,len(tokens),4):
            result=frame(net,tokens[i:i+4].long(),banks[i:i+4].long())
            for k in ("query","key"):
                arr=result[k].flatten(0,1).cpu().numpy().astype(np.float64)
                features.setdefault(k,[]).append(arr)
            covered.append(result["true_retrieved"].flatten().cpu().numpy())
            for grouping,use in (("all",result["valid"]),("far",result["valid"]&(result["age"]>128))):
                gold=result["gold"]&use
                for score in ("score","cosine"):
                    count,delta=mean_distance(result[score],gold,use)
                    key=f"{grouping}/{score}"
                    margins.setdefault(key,np.zeros(2))[:]+=np.asarray([count,delta])
        pooled={k:np.concatenate(v)[indices] for k,v in features.items()}
        if native is None:
            native={k:centered(v) for k,v in pooled.items()}
        stats=summarize(pooled["query"],pooled["key"],native,samples)
        report[step]=dict(geometry=stats,coverage=float(np.concatenate(covered).mean()),
              fixed_record_margin={k:dict(count=int(v[0]),mean=(float(v[1]/v[0]) if v[0]>0 else None))
                                   for k,v in margins.items()})
    path=root/"geometry"/"results"
    path.mkdir(exist_ok=True)
    write(path/f"{seed}-{arm}.json",dict(seed=seed,arm=arm,windows=len(tokens),hosts=len(set(hosts)),
        seal=sha_file(lock),probe=sha_file(root/"geometry"/"PROTOCOL.md"),ages=report))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("arm",choices=ARMS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    trace(a.root,a.prior,a.seed,a.arm)

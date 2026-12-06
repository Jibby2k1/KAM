"""Comparable, causal zero-shot likelihood scoring for fixed benchmark items."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import MODES, Model, loss_outputs
from prepare import TARGETS, WINDOW, sha_file
from train import BATCH, SEEDS, read, write

TASKS=("lambada","hellaswag","arc_easy")


def decoder(net,raw,left):
    window=WINDOW-1 if net.mode=="wide" else 256
    start=WINDOW-window-1
    position=torch.arange(start,WINDOW-1,device=raw.device)
    x=net.embed(raw[:,start:-1])+net.position[start:WINDOW-1]
    causal=position[:,None]>=position
    admissible=(position[None,None]>=left[:,None,None])|torch.eye(window,device=raw.device,dtype=torch.bool)[None]
    mask=(causal[None]&admissible).unsqueeze(1)
    for block in net.decoder:
        b,n,d=x.shape
        q,k,v=block.qkv(block.norm(x)).view(b,n,3,block.heads,d//block.heads).permute(2,0,3,1,4).unbind(0)
        h=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        x=x+block.out(h.transpose(1,2).reshape(b,n,d))
        x=x+block.transition(x)
    h=net.norm(x[:,-TARGETS:])
    return F.linear(h,net.embed.weight).float().log_softmax(-1)


@torch.inference_mode()
def option_scores(net,data,greedy):
    result=[]
    device=next(net.parameters()).device
    total=len(data["raw"])
    for i in range(0,total,BATCH):
        j=slice(i,i+BATCH)
        raw,bank,lo,count=[torch.as_tensor(data[k][j],device=device).long() for k in ("raw","bank","start","count")]
        y=raw[:,-TARGETS:]
        use=torch.arange(TARGETS,device=device)[None,:]<count[:,None]
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            lp=decoder(net,raw,lo)
            r=net.memory(raw,bank,lp,net.embed) if net.memory is not None else None
            loss,_,_=loss_outputs(lp,y,r)
            ll=(-(loss*use).sum(1)).cpu().numpy()
            correct=np.ones(len(raw),bool)
            if greedy:
                if r is None:
                    winner=lp.argmax(-1)
                else:
                    vals,valid,votes,alpha=r
                    probability=(1-alpha.unsqueeze(-1))*lp.exp()
                    probability.scatter_add_(-1,vals,alpha.unsqueeze(-1)*votes*valid)
                    winner=probability.argmax(-1)
                correct=((winner==y)|~use).all(1).cpu().numpy()
        result.extend(zip(ll,correct,strict=True))
    return result


def task_summary(d,predictions):
    seen={}
    for k,(ll,c) in enumerate(predictions):
        i,option,y,l,n=[int(d[u][k]) for u in ("item","option","gold","length","count")]
        rows=seen.setdefault(i,dict(target=y,options=[]))
        assert rows["target"]==y and option==len(rows["options"])
        rows["options"].append((float(ll),bool(c),l,n))
    rows={}
    for k,x in sorted(seen.items()):
        i=x["target"]
        opts=x["options"]
        l,c,_,n=opts[i]
        raw=int(i==max(range(len(opts)),key=lambda j:opts[j][0]))
        norm=int(i==max(range(len(opts)),key=lambda j:opts[j][0]/max(1,opts[j][2])))
        rows[str(k)]=dict(ll=l,tokens=n,exact_greedy=c,sum_choice=raw,char_choice=norm,choices=len(opts))
    return rows


def freeze(root,bench):
    private=root/"run"/"SEALED.json"
    stamp=read(bench/"receipt.json")
    assert stamp["tape"]==read(private)["tape"]
    assert stamp["tokenizer"]==read(private)["tokenizer"]
    assert set(stamp["tasks"])==set(TASKS)
    return dict(prior=sha_file(private),bench=sha_file(bench/"receipt.json"),age=2048,
                score=sha_file(Path(__file__)),rules=sha_file(bench/"BENCHMARKS.md"))


def evaluate(root,bench,seed,mode,seal):
    lock=read(seal)
    assert lock==freeze(root,bench)
    native=read(root/"run"/"SEALED.json")
    fit=root/"run"/f"fit-{seed}-{mode}.json"
    assert sha_file(fit)==native["fit"][fit.name]
    p=root/"run"/f"{seed}-{mode}-2048.pt"
    assert sha_file(p)==read(fit)["trace"]["2048"]["sha256"]
    device=torch.device("cuda")
    net=Model(mode,seed).to(device)
    net.load_state_dict(torch.load(p,map_location=device,weights_only=True))
    net.eval()
    out={}
    meta=read(bench/"receipt.json")
    for task in TASKS:
        a=bench/f"{task}.npz"
        v=meta["tasks"][task]
        assert sha_file(a)==v["sha256"]
        with np.load(a,allow_pickle=False) as file:
            data={k:file[k] for k in file.files}
        result=task_summary(data,option_scores(net,data,greedy=task=="lambada"))
        assert len(result)==v["items"]
        out[task]=result
    target=bench/"run"
    target.mkdir(mode=0o700,exist_ok=True)
    write(target/f"benchmark-{seed}-{mode}.json",dict(seed=seed,mode=mode,seal=sha_file(seal),results=out))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("seal","test"))
    p.add_argument("root",type=Path)
    p.add_argument("bench",type=Path)
    p.add_argument("seed",nargs="?",type=int,choices=SEEDS)
    p.add_argument("mode",nargs="?",choices=MODES)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    s=a.bench/"SEALED.json"
    if a.phase=="seal":
        assert not s.exists()
        write(s,freeze(a.root,a.bench))
    else:
        evaluate(a.root,a.bench,a.seed,a.mode,s)

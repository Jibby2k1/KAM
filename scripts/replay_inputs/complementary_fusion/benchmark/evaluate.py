"""Score fixed classic subsets using the sealed complementary readers."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from fit_complement import blend
from learn_capture import load_model
from masked_features import archived_copy,fields
from prepare import TARGETS,WINDOW,sha_file
from readout import BOUND,SEEDS,read,write
from score_complement import as_model,signature


TASKS=("lambada","hellaswag","arc_easy")
ARMS=("dot","silu","product")


class Masked:
    def __init__(self,model,left):
        self.net=model
        self.left=left

    def model(self,*,input_ids,position_ids,use_cache):
        mask=(position_ids>=self.left[:,None]).long()
        return self.net.model(input_ids=input_ids,position_ids=position_ids,attention_mask=mask,
                              use_cache=use_cache)


def option_tensor(output,probs,y,keep):
    ll=torch.zeros_like(y,dtype=torch.float32)
    ok=torch.ones_like(keep)
    targets=y[keep]
    ll[keep]=probs.gather(-1,targets[:,None]).squeeze(-1).log()
    ok[keep]=probs.argmax(-1)==targets
    output.extend(zip(ll.sum(-1).cpu().tolist(),ok.all(-1).cpu().tolist(),strict=True))


def distribute(p,votes,tokens,mass):
    rows=(1-mass[:,None])*p
    rows.scatter_add_(-1,tokens,mass[:,None]*votes)
    return rows


@torch.inference_mode()
def options(model,dec,basis,embed,copy,registry,d):
    totals={}
    for j in range(0,len(d["raw"]),8):
        k=slice(j,j+8)
        left=torch.as_tensor(d["start"][k],device="cuda")
        count=torch.as_tensor(d["count"][k],device="cuda")
        keep=torch.arange(TARGETS,device="cuda")[None,:]<count[:,None]
        y=torch.as_tensor(d["raw"][k,-TARGETS:].astype(np.int64),device="cuda")
        data=fields(Masked(model,left),dec,embed,basis,copy,d["raw"][k],d["bank"][k],left,keep)
        p=data["base"]
        results=dict(local=p,full=data["full_vocab"])
        for seed in SEEDS:
            base=distribute(p,data["lex_vote"],data["lex_token"],data[f"mass_{seed}"])
            results[f"adaptive/{seed}"]=base
            for arm in ARMS:
                x=data[arm+"_x"]
                valid=data[arm+"_valid"]
                active=valid.any(-1)
                row=registry[seed]["arms"][arm]
                fitted=row["selected"]["fit"]
                logits=10*x[...,0]
                if fitted is None:
                    results[f"{arm}/{seed}"]=base
                    continue
                w=as_model(fitted,p.device)
                logits=logits+w.rank(x).squeeze(-1)
                vote=logits.masked_fill(~valid,-1e10).softmax(-1)*valid
                gate=w.rate((data[arm+"_gate"]-w.center)/w.scale).squeeze(-1).sigmoid()
                geo=distribute(p,vote,data[arm+"_token"],BOUND*active)
                results[f"{arm}/{seed}"]=blend(base,geo,(gate*active)[:,None])
        for key,probs in results.items():
            option_tensor(totals.setdefault(key,[]),probs,y,keep)
    return totals


def summarize(d,options):
    packets={}
    for j,(ll,exact) in enumerate(options):
        i,c,g,t,n=(int(d[k][j]) for k in ("item","option","gold","count","length"))
        row=packets.setdefault(i,dict(gold=g,choices=[]))
        assert g==row["gold"] and len(row["choices"])==c
        row["choices"].append((ll,exact,t,n))
    raw=norm=exact=0
    ll_y=tokens=chance=0.
    for row in packets.values():
        g,v=row["gold"],row["choices"]
        raw+=int(g==max(range(len(v)),key=lambda z:v[z][0]))
        norm+=int(g==max(range(len(v)),key=lambda z:v[z][0]/max(1,v[z][3])))
        ll,ok,t,_=v[g]
        ll_y+=ll
        tokens+=t
        exact+=int(ok)
        chance+=1/len(v)
    n=len(packets)
    return dict(items=n,tokens=int(tokens),exact=exact/n,nll=-ll_y/tokens,
                sum_accuracy=raw/n,char_accuracy=norm/n,random=chance/n)


def run(prior,previous,learned,root):
    seal=root/"SEALED.json"
    assert signature(root)==read(seal)
    registry={s:read(root/"fits"/f"{s}.json") for s in SEEDS}
    model,_=load_model(prior)
    basis,copy=archived_copy(prior,previous,learned)
    dec=model.get_output_embeddings().weight.float()
    embed=model.get_input_embeddings().weight.float()@basis
    bench=learned/"benchmark"
    plan=read(bench/"receipt.json")
    rows={}
    for k in TASKS:
        path=bench/f"{k}.npz"
        assert sha_file(path)==plan["tasks"][k]["sha256"]
        with np.load(path,allow_pickle=False) as z:
            d={a:z[a] for a in z.files}
        r=options(model,dec,basis,embed,copy,registry,d)
        rows[k]={s:summarize(d,v) for s,v in r.items()}
    write(root/"benchmark"/"result.json",dict(seal=sha_file(seal),
          earlier_receipt=sha_file(bench/"receipt.json"),tasks=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prior","previous","learned","root"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.previous,a.learned,a.root)

"""Evaluate classic fixed probes without changing any selected state or copy weights."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from learn_capture import batch, load_model
from learn_fit import weights_tensor, with_model, x_fields
from learn_score import signature
from prepare import TARGETS, WINDOW, sha_file
from prior_formats import TASKS
from readout import BOUND, SEEDS, read, start, weights, write


class Masked:
    def __init__(self,net,left):
        self.net=net
        self.left=left
        self.trace={}

    def model(self,*,input_ids,position_ids,use_cache):
        mask=(position_ids>=self.left[:,None]).long()
        v=self.net.model(input_ids=input_ids,position_ids=position_ids,
                         attention_mask=mask,use_cache=use_cache)
        self.trace[input_ids.shape[1]]=v.last_hidden_state[:,-TARGETS:].float()
        return v


def projection(floor,r):
    beta=torch.ones_like(r[...,:1])
    for _ in range(10):
        scaled=r*beta
        slope=(r*(scaled>floor)).sum(-1,keepdim=True).clamp_min(1e-12)
        volume=torch.maximum(scaled,floor).sum(-1,keepdim=True)
        beta=(beta-(volume-1)/slope).clamp(BOUND,1.)
    spare=(beta*r-floor).clamp_min(0)
    n=spare.sum(-1,keepdim=True)
    assert torch.all((n-BOUND).abs()<3e-6)
    return floor+BOUND*spare/n


def options(net,dec,bases,lift,embeds,copy,fits,data):
    collected={}
    for i in range(0,len(data["raw"]),8):
        grab=slice(i,i+8)
        raw_np=data["raw"][grab]
        addresses=data["bank"][grab]
        left=torch.as_tensor(data["start"][grab],device="cuda")
        length=torch.as_tensor(data["count"][grab],device="cuda")
        valid=torch.arange(TARGETS,device="cuda")[None,:]<length[:,None]
        y=torch.as_tensor(raw_np[:,-TARGETS:].astype(np.int64),device="cuda")
        wrapper=Masked(net,left)
        f=batch(wrapper,dec,bases,embeds,copy,raw_np,addresses,False)
        local=linear(wrapper.trace[256],dec).log_softmax(-1)
        full=linear(wrapper.trace[WINDOW-1],dec).log_softmax(-1)
        assert torch.allclose(local.gather(-1,y[...,None]).squeeze(-1),f["local"],atol=1e-6,rtol=0)
        target=y[valid]
        local=local[valid]
        by_arm={"local":local.exp(),"full":full[valid].exp()}
        p=local.exp()
        loc,depth=torch.as_tensor(addresses.astype(np.int64),device="cuda").unbind(-1)
        real=torch.as_tensor(raw_np.astype(np.int64),device="cuda")
        vals=real[torch.arange(len(real),device="cuda")[:,None,None],loc]
        t=torch.arange(WINDOW-TARGETS,WINDOW,device="cuda")[None,:,None]
        age=(t-loc).clamp_min(1).float().log2()/10
        flat=(depth>0).cpu().numpy().reshape(-1,depth.shape[-1])
        origin=start(dict(depth=depth.cpu().numpy(),age=(t-loc).cpu().numpy())).reshape(flat.shape)
        w=torch.as_tensor(weights(dict(valid=flat),origin).reshape(depth.shape),device="cuda",dtype=torch.float32)
        st=torch.stack(((depth>0).float().mean(-1),(w*depth/8).sum(-1),(w*age).sum(-1)),-1)
        f={k:v[valid] for k,v in f.items()}
        st,w,vals=st[valid],w[valid],vals[valid]
        for seed,c in copy.items():
            qq,ii=f["random_q"]/c["scale"][0],f["random_identity"]/c["scale"][1]
            gate=torch.cat((qq,ii,qq*ii,st),-1)@c["weight"]+c["bias"]
            a=BOUND*gate.sigmoid()*f["active"]
            result=(1-a[...,None])*p
            result.scatter_add_(-1,vals,a[...,None]*w)
            by_arm[f"adaptive/{seed}"]=result
            for name in ("query","identity","ordered"):
                arm=fits[seed]["arms"][name]
                z=weights_tensor(arm["standard"])
                selected=arm["selected"]["nonlinear"]
                features=(x_fields(f,"pca",name)-z["mean"])/z["std"]
                delta=with_model(features,selected["fit"])*z["target_scale"]*selected["scale"]
                proposed=(local+linear(delta,lift)).softmax(-1)
                by_arm[f"{name}/{seed}"]=projection((1-BOUND)*p,proposed)
        for name,v in by_arm.items():
            token=v.gather(-1,target[:,None]).squeeze(-1).log()
            loggold=torch.zeros_like(y,dtype=torch.float32)
            loggold[valid]=token
            ll=loggold.sum(-1).cpu().numpy()
            matched=torch.ones_like(valid)
            matched[valid]=v.argmax(-1)==target
            exact=matched.all(-1).cpu().numpy()
            collected.setdefault(name,[]).extend(zip(ll.tolist(),exact.tolist(),strict=True))
    return collected


def summary(d,choice):
    by={}
    for k,(ll,exact) in enumerate(choice):
        row,option,y,n,c=(int(d[nm][k]) for nm in ("item","option","gold","count","length"))
        item=by.setdefault(row,dict(gold=y,options=[]))
        assert option==len(item["options"]) and y==item["gold"]
        item["options"].append((ll,exact,n,c))
    correct=exact_gold=norm=0
    total_tokens=total_ll=chance=0.
    for v in by.values():
        g,x=v["gold"],v["options"]
        correct+=int(g==max(range(len(x)),key=lambda j:x[j][0]))
        norm+=int(g==max(range(len(x)),key=lambda j:x[j][0]/max(1,x[j][3])))
        ll,exact,n,_=x[g]
        total_tokens+=n
        total_ll+=ll
        exact_gold+=int(exact)
        chance+=1/len(x)
    return dict(items=len(by),tokens=int(total_tokens),target_nll=float(-total_ll/total_tokens),
          exact=exact_gold/len(by),sum_accuracy=correct/len(by),
          char_accuracy=norm/len(by),random=float(chance/len(by)))


@torch.inference_mode()
def run(prior,previous,study,bench):
    sealed=study/"SEALED.json"
    assert read(sealed)==signature(study,previous)
    rc=read(bench/"receipt.json")
    model,_=load_model(prior)
    dec=model.get_output_embeddings().weight.float()
    with np.load(study/"basis.npz",allow_pickle=False) as z:
        bases={k:torch.as_tensor(z[k],device="cuda") for k in z.files}
    lift=dec@bases["pca"]
    embeddings={k:model.get_input_embeddings().weight.float()@b for k,b in bases.items()}
    copy={}
    for seed in SEEDS:
        d=read(previous/"fits"/f"{seed}.json")["arms"]["adaptive"]["state"]
        copy[seed]=dict(scale=d["scale"],weight=torch.as_tensor(d["gate.weight"][0],device="cuda"),
                        bias=d["gate.bias"][0])
    fits={s:read(study/"fits"/f"pca-{s}.json") for s in SEEDS}
    out={}
    for task in TASKS:
        p=bench/f"{task}.npz"
        assert sha_file(p)==rc["tasks"][task]["sha256"]
        with np.load(p,allow_pickle=False) as z:
            data={k:z[k] for k in z.files}
        out[task]={k:summary(data,v) for k,v in options(model,dec,bases,lift,embeddings,copy,fits,data).items()}
    write(bench/"result.json",dict(bench=sha_file(bench/"receipt.json"),seal=sha_file(sealed),
          protocol=sha_file(bench/"PROTOCOL.md"),tasks=out))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prior","previous","study","bench"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.previous,a.study,a.bench)

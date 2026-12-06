"""Fit equal-capacity adapters under three coupled or uncoupled token objectives."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from adapter_fixture import BLOCKS, install
from score_cross import pinned_model,pretrained_cache
from train import NAMES,SEEDS,cache_components,read,sha,write

PROTOCOL="c5dde70b2de0717c9740d6c6300f0dc5eb958df25238cb2b0e2a02877673cf05"
FIT_SOURCE="4f4451856ad4d1827ec9e0b77c7a5ebb1b9a8bc166135eaeae55d4ff50317260"
ARMS=("retained","independent","plain")
READS=("retained","independent","fresh","plain")
PANELS=("england","vanloon","washington")
AGES=(0,128,256,512,768,1024)
BATCH=8


def adapter_state(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}


def restore(model,state):
    with torch.no_grad():
        slots={n:p for n,p in model.named_parameters() if p.requires_grad}
        if set(slots)!=set(state):
            raise ValueError("incomplete adapter state")
        for n,p in slots.items():
            p.copy_(state[n])


def initialized(root,seed,device):
    model=pinned_model(root,device)
    params=install(model,seed)
    if sum(p.numel() for p in params)!=36864:
        raise ValueError("wrong trainable count")
    return model,params


def score_batch(model,tape,rows,device,coeff,training):
    win,first,second,age,depth=(torch.from_numpy(tape[k][rows]).to(device) for k in NAMES)
    x=win[:,:128].long()
    y=win[:,65:].long()
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=training and device.type=="cuda"):
        hidden=model.transformer(x,use_cache=False).last_hidden_state[:,64:]
        logits=model.lm_head(hidden)
    base=F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction="none").reshape(y.shape)
    components,trace=cache_components((-base).exp(),y,first,second,age,depth,coeff)
    loss={n:-x.log() for n,x in components.items()}
    loss["plain"]=base
    return loss,trace


@torch.inference_mode()
def evaluate(model,tape,device,coeff):
    out={}
    for start in range(0,len(tape["windows"]),BATCH):
        losses,trace=score_batch(model,tape,slice(start,start+BATCH),device,coeff,False)
        for key,val in {**losses,**trace}.items():
            out.setdefault(key,[]).append(val.cpu().numpy().ravel())
    out={key:np.concatenate(arrays) for key,arrays in out.items()}
    no=~out["support"]
    for read_rule in ("retained","independent"):
        np.testing.assert_array_equal(out[read_rule][no],out["fresh"][no])
    return out


def checkpoint_metrics(state):
    stats={}
    for idx in BLOCKS:
        pref=f"transformer.h.{idx}.attn.c_proj"
        l=state[pref+".left.weight"].numpy().astype(np.float64)
        r=state[pref+".right.weight"].numpy().astype(np.float64)
        _, qr=np.linalg.qr(r)
        _, ql=np.linalg.qr(l.T)
        values=np.linalg.svd(qr@ql.T,compute_uv=False)
        stats[str(idx)]={"frob":float(np.linalg.norm(values)),"singular_values":values.tolist()}
    return stats


def input_check(root):
    if sha(root/"PROTOCOL.md")!=PROTOCOL or sha(root/"fit-source.json")!=FIT_SOURCE:
        raise ValueError("locked fit source changed")
    return json.loads((root/"fit-source.json").read_text())


def fit(root,seed,device,smoke=False):
    received=input_check(root)
    train,_=read(root,received,"train")
    dev,_=read(root,received,"dev")
    coeff=pretrained_cache(device)
    folder=root/f"seed-{seed}"
    folder.mkdir()
    total=2 if smoke else AGES[-1]
    ages=(0,1,2) if smoke else AGES
    if smoke:
        dev={k:v[:BATCH] for k,v in dev.items()}
    orders=np.random.default_rng(seed+349)
    needed=total*BATCH
    examples=len(train["windows"])
    order=np.concatenate([orders.permutation(examples) for _ in range(math.ceil(needed/examples))])[:needed].reshape(total,BATCH)
    seal={"protocol":PROTOCOL,"fit_source":FIT_SOURCE,"code":sha(Path(__file__)),
          "adapter_code":sha(Path(__file__).with_name("adapter_fixture.py")),
          "device":str(device),"torch":str(torch.__version__),"initial":None,
          "order":hashlib.sha256(order.tobytes()).hexdigest(),"exposures":needed*64,"arms":{},"smoke":smoke}
    for arm in ARMS:
        model,params=initialized(root,seed,device)
        init=hashlib.sha256(b"".join(w.numpy().tobytes() for w in adapter_state(model).values())).hexdigest()
        if seal["initial"] is None:
            seal["initial"]=init
        if seal["initial"]!=init:
            raise ValueError("unpaired initial weights")
        optimizer=torch.optim.AdamW(params,lr=.0002,weight_decay=.01,fused=device.type=="cuda")
        choice=(math.inf,None)
        checkpoints={}
        recent=[]
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start=time.monotonic()
        for step in range(total+1):
            if step in ages:
                predictions=evaluate(model,dev,device,coeff)
                measurements={read_rule:float(predictions[read_rule].mean(dtype=np.float64)) for read_rule in READS}
                state=adapter_state(model)
                path=folder/f"{arm}-{step}.pt"
                torch.save(state,path)
                checkpoints[str(step)]={"sha256":sha(path),"nll":measurements,"geometry":checkpoint_metrics(state),
                                        "train_nll":float(torch.stack(recent).mean().item()) if recent else None}
                recent.clear()
                candidate=(measurements[arm],step)
                choice=min(choice,candidate) if choice[1] is not None else candidate
                print(seed,arm,step,round(candidate[0],6),flush=True)
            if step==total:
                break
            optimizer.param_groups[0]["lr"]=.0002*min(1.,(step+1)/32)*(.2+.8*(1+math.cos(math.pi*step/total))/2)
            optimizer.zero_grad(set_to_none=True)
            losses,_=score_batch(model,train,order[step],device,coeff,True)
            loss=losses[arm].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            optimizer.step()
            recent.append(loss.detach())
        seal["arms"][arm]={"selected":choice[1],"checkpoints":checkpoints,
                           "seconds":time.monotonic()-start,
                           "peak_cuda_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None}
        del model,params,optimizer
    write(folder/"seal.json",seal)


def held(root,seed,device):
    input_check(root)
    source_path=root/"held-source.json"
    source=json.loads(source_path.read_text())
    if source["protocol"]!=PROTOCOL:
        raise ValueError("held source protocol changed")
    all_seals={str(n):root/f"seed-{n}/seal.json" for n in SEEDS}
    for path in all_seals.values():
        other=json.loads(path.read_text())
        if (other["smoke"] or other["exposures"]!=524288 or other["protocol"]!=PROTOCOL or
                other["code"]!=sha(Path(__file__)) or other["adapter_code"]!=sha(Path(__file__).with_name("adapter_fixture.py"))):
            raise ValueError("missing or incompatible paired fit")
    folder=root/f"seed-{seed}"
    seal=json.loads(all_seals[str(seed)].read_text())
    model,_=initialized(root,seed,device)
    baseline=adapter_state(model)
    coeff=pretrained_cache(device)
    receipt={"seals":{k:sha(p) for k,p in all_seals.items()},"source":sha(source_path),"domains":{}}
    for name in PANELS:
        tape,groups=read(root,source,name)
        results={"groups":np.repeat(groups,64)}
        restore(model,baseline)
        initial=evaluate(model,tape,device,coeff)
        results.update({f"initial_{k}":initial[k] for k in READS})
        for arm in ARMS:
            selection=seal["arms"][arm]
            at=str(selection["selected"])
            p=folder/f"{arm}-{at}.pt"
            if sha(p)!=selection["checkpoints"][at]["sha256"]:
                raise ValueError("selected adapter changed")
            restore(model,torch.load(p,weights_only=True,map_location="cpu"))
            data=evaluate(model,tape,device,coeff)
            results.update({f"{arm}_{k}":data[k] for k in READS})
            for k in ("support","joint_correct","different_record_only"):
                np.testing.assert_array_equal(data[k],initial[k])
                results[k]=initial[k]
        out=folder/f"held-{name}.npz"
        if out.exists():
            raise FileExistsError(out)
        np.savez_compressed(out,**results)
        receipt["domains"][name]={"sha256":sha(out),"targets":len(results["groups"])}
    write(folder/"held.json",receipt)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","held"))
    p.add_argument("root",type=Path)
    p.add_argument("--seed",default=SEEDS[0],type=int,choices=SEEDS)
    p.add_argument("--device",default="cpu")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.stage=="fit":
        fit(a.root,a.seed,torch.device(a.device),a.smoke)
    else:
        held(a.root,a.seed,torch.device(a.device))

"""Matched pretrained adaptation with a frozen teacher and signed memory contrast."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from adapt import AGES,BATCH,FIT_SOURCE,READS,adapter_state,checkpoint_metrics,evaluate,initialized,restore
from adapter_fixture import BLOCKS
from score_cross import pinned_model,pretrained_cache
from train import NAMES,SEEDS,cache_components,read,sha,write

PROTOCOL="19476454b4748f8bc9dbfca8d8b9031d4fdc8445b32745a49ccf57214838db58"
ARMS=("contrast","retained","independent")
PANELS=("england","machiavelli","nietzsche")


def training_terms(model,teacher,tape,rows,device,coeff):
    win,first,second,age,depth=(torch.from_numpy(tape[k][rows]).to(device) for k in NAMES)
    x=win[:,:128].long()
    y=win[:,65:].long()
    with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
        teacher_hidden=teacher.transformer(x,use_cache=False).last_hidden_state[:,64:]
        teacher_output=teacher.lm_head(teacher_hidden)
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
        h=model.transformer(x,use_cache=False).last_hidden_state[:,64:]
        out=model.lm_head(h)
    t=teacher_output.float().log_softmax(-1)
    s=out.float().log_softmax(-1)
    anchor=(t.exp()*(t-s)).sum(-1).mean()
    local=torch.gather(s,-1,y[...,None]).squeeze(-1).exp()
    answers,trace=cache_components(local,y,first,second,age,depth,coeff)
    lr=-answers["retained"].log()
    li=-answers["independent"].log()
    return {"contrast":5*(lr-li).mean()+4*anchor,"retained":lr.mean()+4*anchor,
            "independent":li.mean()+4*anchor},anchor,(lr-li),trace["support"]


def validate_source(root):
    if sha(root/"PROTOCOL.md")!=PROTOCOL or sha(root/"fit-source.json")!=FIT_SOURCE:
        raise ValueError("train or protocol input changed")
    return json.loads((root/"fit-source.json").read_text())


def fixture(root):
    receipt=validate_source(root)
    source,_=read(root,receipt,"dev")
    device=torch.device("cpu")
    model,params=initialized(root,SEEDS[0],device)
    teacher=pinned_model(root,device)
    terms,kl,diff,supported=training_terms(model,teacher,source,slice(0,2),device,pretrained_cache(device))
    torch.testing.assert_close(kl,torch.zeros_like(kl),atol=0,rtol=0)
    torch.testing.assert_close(diff[~supported],torch.zeros_like(diff[~supported]),atol=0,rtol=0)
    for name,loss in terms.items():
        grads=torch.autograd.grad(loss,params,retain_graph=True)
        assert all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads)>0,name
    print("At the shared start KL is exactly zero, unsupported memory contrasts are exactly zero, and all objectives reach the adapters.")


def fit(root,seed,device):
    source=validate_source(root)
    train,_=read(root,source,"train")
    dev,_=read(root,source,"dev")
    teacher=pinned_model(root,device)
    coefficient=pretrained_cache(device)
    folder=root/f"seed-{seed}"
    folder.mkdir()
    rng=np.random.default_rng(seed+349)
    steps=AGES[-1]
    n=len(train["windows"])
    schedule=np.concatenate([rng.permutation(n) for _ in range(math.ceil(steps*BATCH/n))])[:steps*BATCH].reshape(steps,BATCH)
    seal={"protocol":PROTOCOL,"fit_source":FIT_SOURCE,"code":sha(Path(__file__)),
          "schedule":hashlib.sha256(schedule.tobytes()).hexdigest(),"torch":str(torch.__version__),
          "exposures":steps*BATCH*64,"initial":None,"arms":{}}
    for arm in ARMS:
        model,params=initialized(root,seed,device)
        initial=hashlib.sha256(b"".join(v.numpy().tobytes() for v in adapter_state(model).values())).hexdigest()
        if seal["initial"] is None:
            seal["initial"]=initial
        if initial!=seal["initial"]:
            raise ValueError("paired start changed")
        optimizer=torch.optim.AdamW(params,lr=.0002,weight_decay=.01,fused=device.type=="cuda")
        best=(math.inf,-1)
        history={}
        recent=[]
        kls=[]
        start=time.monotonic()
        for step in range(steps+1):
            if step in AGES:
                dev_eval=evaluate(model,dev,device,coefficient)
                scores={r:float(dev_eval[r].mean(dtype=np.float64)) for r in READS}
                if step==0:
                    base=scores["plain"]
                eligible=scores["plain"]-base<=.001
                state=adapter_state(model)
                path=folder/f"{arm}-{step}.pt"
                torch.save(state,path)
                history[str(step)]={"nll":scores,"sha256":sha(path),"eligible":eligible,
                                    "geometry":checkpoint_metrics(state),
                                    "fit_objective":float(torch.stack(recent).mean().item()) if recent else None,
                                    "fit_kl":float(torch.stack(kls).mean().item()) if kls else None}
                print(seed,arm,step,round(scores["retained"],6),round(scores["plain"]-base,6),eligible,flush=True)
                if eligible:
                    best=min(best,(scores["retained"],step))
                recent.clear()
                kls.clear()
            if step==steps:
                break
            optimizer.param_groups[0]["lr"]=.0002*min(1.,(step+1)/32)*(.2+.8*(1+math.cos(math.pi*step/steps))/2)
            optimizer.zero_grad(set_to_none=True)
            terms,kl,_,_=training_terms(model,teacher,train,schedule[step],device,coefficient)
            objective=terms[arm]
            objective.backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            optimizer.step()
            recent.append(objective.detach())
            kls.append(kl.detach())
        seal["arms"][arm]={"checkpoints":history,"selected":best[1],"seconds":time.monotonic()-start}
        del model,params,optimizer
    write(folder/"seal.json",seal)


def held(root,seed,device):
    validate_source(root)
    ref=root/"held-source.json"
    source=json.loads(ref.read_text())
    if source["protocol"]!=PROTOCOL:
        raise ValueError("unregistered holdout")
    paths={str(s):root/f"seed-{s}/seal.json" for s in SEEDS}
    for path in paths.values():
        d=json.loads(path.read_text())
        if d["code"]!=sha(Path(__file__)) or d["protocol"]!=PROTOCOL or d["exposures"]!=524288:
            raise ValueError("missing or incompatible fit seal")
    folder=root/f"seed-{seed}"
    selection=json.loads(paths[str(seed)].read_text())
    model,_=initialized(root,seed,device)
    coeff=pretrained_cache(device)
    initial=adapter_state(model)
    report={"source":sha(ref),"seals":{k:sha(v) for k,v in paths.items()},"domains":{}}
    patches={"frozen":initial}
    for arm in ARMS:
        summary=selection["arms"][arm]
        for tag,step in (("selected",summary["selected"]),("final",AGES[-1])):
            file=folder/f"{arm}-{step}.pt"
            if sha(file)!=summary["checkpoints"][str(step)]["sha256"]:
                raise ValueError("checkpoint does not match fit seal")
            patches[f"{arm}_{tag}"]=torch.load(file,map_location="cpu",weights_only=True)
    for name in PANELS:
        data,groups=read(root,source,name)
        out={"groups":np.repeat(groups,64)}
        strata=("support","joint_correct","different_record_only")
        for label,state in patches.items():
            restore(model,state)
            pred=evaluate(model,data,device,coeff)
            for k in strata:
                if k in out:
                    np.testing.assert_array_equal(out[k],pred[k])
                out[k]=pred[k]
            for mode in READS:
                out[f"{label}_{mode}"]=pred[mode]
        path=folder/f"held-{name}.npz"
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path,**out)
        report["domains"][name]={"sha256":sha(path),"targets":len(out["groups"])}
    write(folder/"held.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fixture","fit","held"))
    parser.add_argument("root",type=Path)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=SEEDS[0])
    parser.add_argument("--device",default="cpu")
    a=parser.parse_args()
    torch.set_num_threads(2)
    if a.stage=="fixture":
        fixture(a.root)
    else:
        {"fit":fit,"held":held}[a.stage](a.root,a.seed,torch.device(a.device))

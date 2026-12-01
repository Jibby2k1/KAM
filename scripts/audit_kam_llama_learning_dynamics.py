#!/usr/bin/env python3
"""Measure early gradients and support usage in the native Llama adapter family."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from eval_kam_wikitext_full import DEVICE
from kam_adapter_preservation import LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld01-ld06-native-llama-dynamics-v1"
ARMS = ("kam","dot")
AGES = (0,1,2,4,8,16,24,32,48,64,96,128,160,192,224,256)
DATASETS = ("wiki","code","math")
PREMISES = ("train_tokens","exposure_sha256","new_trainable_parameters","token_manifest_sha256","revision")
PROBES = 12
CONTEXT = 512
TARGET = 128
SUPPORTS = 256


def stages(original, work):
    named={"tokens":original/"token-manifest.json","weights":original/"model-sha256.txt",
           "registrar":original/"model-origin.txt"}
    original_spec=read(named["tokens"])
    rng=np.random.default_rng(572082)
    panels={}
    for scope in ("validation","test"):
        panels[scope]={}
        for d in DATASETS:
            name=f"{d}-{scope}"
            row=original_spec[name]
            src=original/f"{name}.u32"
            assert digest(src)==row["sha256"]
            count=src.stat().st_size//4
            start=32768 if scope=="test" else 0
            candidates=np.arange(start,count-(CONTEXT+1),1024)
            positions=sorted(rng.choice(candidates,size=PROBES,replace=False).tolist())
            panels[scope][d]={"token_sha256":row["sha256"],"positions":positions}
    old={}
    for seed,arm in product(SEEDS,ARMS):
        label=key(seed,LOW_RATE_KL_RECIPE,arm)
        p=original/f"train-{label}.json"
        q=read(p)
        old[f"{seed}-{arm}"]={"original_sha256":digest(p),"exposure":{k:q[k] for k in PREMISES},
                             "untouched_checkpoint":q["adapter_sha256"]}
    trainer=Path(__file__).with_name("train_kam_adapter_preservation.py")
    write_json(work/"llama-trajectory-manifest.json",{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),
               "trainer_sha256":digest(trainer),"metadata_sha256":{k:digest(v) for k,v in named.items()},
               "locked_originals":old,"test_geometries":panels,"ages":AGES,"context":CONTEXT,"target_count":TARGET})


class Observer:
    def __init__(self,folder,arm):
        self.folder=folder
        self.arm=arm
        self.folder.mkdir(parents=True,exist_ok=True)
        progress=self.folder/"progress.json"
        prior=read(progress) if progress.exists() else {"points":{},"observer_seconds":0.}
        self.points=prior["points"]
        self.record_time=prior["observer_seconds"]
        self.current={}

    def wants(self,step):
        return step in AGES

    def before_update(self,stack):
        start=perf_counter()
        self.current={}
        for i,m in enumerate(stack.modules):
            named=m.named_parameters()
            data={}
            for name,p in named:
                assert p.grad is not None, name
                g=p.grad.detach()
                state={"gradient_l2":float(g.float().norm())}
                if self.arm=="kam" and name=="experts.values":
                    state["support_gradient_l2"]=g.float().norm(dim=-1).tolist()
                    state["value_rows_nonzero_grad"]=int((g.abs().sum(dim=-1)>0).sum())
                data[name]=state
            self.current[str(i)]=data
        self.record_time+=perf_counter()-start

    def checkpoint(self,step,stack,optimizer,ce,kl):
        if not self.wants(step):
            raise ValueError("Restart state is not a registered observation point")
        from train_kam_pretrained import save
        import torch

        start=perf_counter()
        file=self.folder/f"{step}.pt"
        state={}
        for i,m in enumerate(stack.modules):
            data={}
            for name,p in m.named_parameters():
                result={"parameter_l2":float(p.detach().float().norm())}
                if self.arm=="kam" and name=="experts.values":
                    mean=optimizer.state[p].get("exp_avg",torch.zeros_like(p))
                    result["support_first_Adam_moment_l2"]=mean.detach().float().norm(dim=-1).tolist()
                    result["value_rows_with_momentum"]=int((mean.abs().sum(dim=-1)>0).sum())
                data[name]=result
            state[str(i)]=data
        save(file,{"step":step,"adapter":stack.modules.state_dict(),"optimizer":optimizer.state_dict(),
                   "cuda_rng":torch.cuda.get_rng_state(),"cpu_rng":torch.get_rng_state()})
        self.points[str(step)]={"grads":self.current if step else {},"parameters":state,
                               "snapshot_sha256":digest(file),"ce":float(ce.detach()) if ce is not None else None,
                               "kl":float(kl.detach()) if kl is not None else None}
        self.record_time+=perf_counter()-start
        write_json(self.folder/"progress.json",{"points":self.points,"observer_seconds":self.record_time})


def load_arrays(original,spec):
    out={}
    for domain in DATASETS:
        for split in ("validation","test"):
            cell=spec["test_geometries"][split][domain]
            source=original/f"{domain}-{split}.u32"
            assert digest(source)==cell["token_sha256"]
            tape=np.fromfile(source,dtype="<u4")
            out[domain,split]=np.stack([tape[i:i+CONTEXT+1] for i in cell["positions"]]).astype(np.int64)
            assert out[domain,split].shape == (PROBES,CONTEXT+1)
    return out


def evaluate(model,stack,arm,inputs,phase):
    import torch
    from torch.nn.functional import cross_entropy
    from kam_pretrained_adapters import mixed_precision

    result={}
    with torch.inference_mode(),mixed_precision():
        for domain in DATASETS:
            values=[]
            counts=np.zeros((len(stack.modules),SUPPORTS),dtype=np.int64)
            masses=np.zeros_like(counts,dtype=np.float64)
            total_ratio=np.zeros(len(stack.modules))
            hooks=[]
            for i,m in enumerate(stack.modules):
                if arm=="kam":
                    def capture(_expert,args,_out,index=i):
                        route=args[1]
                        idx=route.indices.detach().cpu().numpy().reshape(-1)
                        w=route.weights.detach().cpu().float().numpy().reshape(-1)
                        counts[index]+=np.bincount(idx,minlength=SUPPORTS)
                        masses[index]+=np.bincount(idx,weights=w,minlength=SUPPORTS)
                    hooks.append(m.experts.register_forward_hook(capture))
                def capture_norm(_adapter,args,result,index=i):
                    x=args[0].float()
                    residual=(result.float()-x).norm()
                    total_ratio[index]+=float(residual/x.norm())
                hooks.append(m.register_forward_hook(capture_norm))
            try:
                x=torch.as_tensor(inputs[domain,phase],device="cuda")
                stack.context(None,False)
                for mini in x.split(4):
                    hidden=model.model(input_ids=mini[:,:-1],use_cache=False).last_hidden_state[:,-TARGET:]
                    logits=model.lm_head(hidden).float()
                    losses=cross_entropy(logits.flatten(0,1),mini[:,-TARGET:].reshape(-1),reduction="none")
                    values.extend(losses.view(-1,TARGET).mean(-1).tolist())
            finally:
                for h in hooks:
                    h.remove()
            assert len(values)==PROBES
            result[domain]={"nll":values,"residual_ratio":(total_ratio/(PROBES//4)).tolist(),
                           "visits":counts.tolist() if arm=="kam" else None,
                           "weight_mass":masses.tolist() if arm=="kam" else None}
    return result


def run(work,original,seed,arm):
    import torch
    from kam_adapter_preservation import layers_for, load_registered_model
    from kam_pretrained_adapters import AdapterStack
    from train_kam_adapter_preservation import train

    assert torch.cuda.get_device_name() == DEVICE
    path=work/"llama-trajectory-manifest.json"
    spec=read(path)
    assert spec["source_sha256"]==digest(Path(__file__)) and spec["protocol"]==PROTOCOL
    assert spec["trainer_sha256"]==digest(Path(__file__).with_name("train_kam_adapter_preservation.py"))
    selected=spec["locked_originals"][f"{seed}-{arm}"]
    assert digest(original/f"train-{key(seed,LOW_RATE_KL_RECIPE,arm)}.json")==selected["original_sha256"]
    training=work/f"{seed}-{arm}"
    training.mkdir(exist_ok=True)
    sources=[original/name for name in ("model","token-manifest.json","model-sha256.txt","model-origin.txt")]
    sources.extend(original.glob("*.u32"))
    for src in sources:
        link=training/src.name
        if not link.is_symlink():
            link.symlink_to(src)
        assert link.resolve()==src.resolve()
    observer=Observer(training/"snapshots",arm)
    receipt=training/f"train-{key(seed,LOW_RATE_KL_RECIPE,arm)}.json"
    if not receipt.exists():
        train(training,seed,LOW_RATE_KL_RECIPE,arm,
              intervention={"protocol":PROTOCOL,"manifest_sha256":digest(path)},observer=observer)
    fit=read(receipt)
    assert all(fit[key]==value for key,value in selected["exposure"].items())
    points=read(observer.folder/"progress.json")
    assert set(points["points"])==set(map(str,AGES))
    data=load_arrays(original,spec)
    model,_=load_registered_model(original)
    stack=AdapterStack(model,arm,seed=seed,layers=layers_for(model))
    table={}
    for age in AGES:
        artifact=observer.folder/f"{age}.pt"
        assert digest(artifact)==points["points"][str(age)]["snapshot_sha256"]
        state=torch.load(artifact,map_location="cpu",weights_only=True)
        assert state["step"]==age
        stack.modules.load_state_dict(state["adapter"])
        table[str(age)]={"validation":evaluate(model,stack,arm,data,"validation")}
        if age in (0,256):
            table[str(age)]["sealed_test"]=evaluate(model,stack,arm,data,"test")
    stack.close()
    write_json(work/f"llama-trajectory-{seed}-{arm}.json",{"protocol":PROTOCOL,"gpu":DEVICE,"torch":str(torch.__version__),
              "manifest_sha256":digest(path),"source_sha256":spec["source_sha256"],"seed":seed,"arm":arm,
              "fit":fit,"observation":points,"probes":table})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run"))
    p.add_argument("work",type=Path)
    p.add_argument("original",type=Path)
    p.add_argument("--index",type=int,choices=range(len(SEEDS)*len(ARMS)))
    a=p.parse_args()
    if a.action=="freeze":
        stages(a.original,a.work)
    else:
        assert a.index is not None
        seed,arm=list(product(SEEDS,ARMS))[a.index]
        run(a.work,a.original,seed,arm)

#!/usr/bin/env python3
"""Measure routed support specialization and test its causal utility."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import D, OPTIONS, PANEL, SEEDS, TASKS, WIDTH, bundle_hash, file_hash, generate, model
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld06-mixed-support-use-v1"
ARMS = ("K0","K1")
AGES = (0,1024,4096)
REMOVE = 4
RANDOM = 4


class RestrictedRouter(nn.Module):
    def __init__(self, router, kept):
        super().__init__()
        self.router = router
        self.register_buffer("kept",torch.as_tensor(kept,dtype=torch.long))

    def forward(self,x,key):
        out = self.router(x,key.index_select(0,self.kept))
        out.indices = self.kept[out.indices]
        out.num_supports = key.size(0)
        return out


def material(kind):
    seed,split = {"development": (804331, 2333), "test": (804347, 2399)}[kind]
    data = generate(seed,split,PANEL,WIDTH)
    pins = {t: bundle_hash(*r) for t,r in zip(TASKS,data,strict=True)}
    return [(torch.as_tensor(x,dtype=torch.long),y) for x,y in data],pins


def norm_entropy(x):
    p = x/x.sum()
    return float(-(p[p>0]*np.log(p[p>0])).sum())


@torch.inference_mode()
def routed(net, x):
    taps = [[] for _ in net.memory_layers]
    hs = []
    for i,layer in enumerate(net.memory_layers):
        def hook(_,args,out,i=i):
            nodes = args[0].reshape(-1,WIDTH,D)[:, -1]
            idx = out.indices.reshape(-1,WIDTH,out.indices.size(-1))[:, -1]
            weights = out.weights.reshape(idx.size(0),WIDTH,idx.size(1))[:, -1]
            scores = nodes @ args[1].T
            edge = scores.topk(idx.size(1)+1).values[:, -2:]
            taps[i].append((idx.numpy(),weights.numpy(),(edge[:,0]-edge[:,1]).numpy()))
        hs.append(layer.router.register_forward_hook(hook))
    try:
        for batch in x.split(64):
            net(batch)
    finally:
        for h in hs:
            h.remove()
    summaries = []
    for layer, blocks in zip(net.memory_layers,taps,strict=True):
        idx,weights,margin = (np.concatenate([row[i] for row in blocks]) for i in (0,1,2))
        count = np.bincount(idx.reshape(-1),minlength=len(layer.keys))
        mass = np.bincount(idx.reshape(-1),weights=weights.reshape(-1),minlength=len(layer.keys))
        summaries.append({
            "assignment_counts":count.tolist(),"routing_mass":mass.tolist(),"dead_count":int((count==0).sum()),
            "effective_assignment_count":float(np.exp(norm_entropy(count))),
            "effective_mass_count":float(np.exp(norm_entropy(mass))),"mean_top_four_margin":float(margin.mean()),
            "mean_row_entropy":float(-(weights*np.log(weights.clip(min=1e-30))).sum(axis=1).mean()),
        })
    return summaries


@torch.inference_mode()
def loss(net,x,y):
    scores = torch.cat([net(row)[:, -1, :OPTIONS].log_softmax(-1) for row in x.split(64)])
    return -scores.numpy()[np.arange(len(y)),y]


@contextmanager
def discard(net,removed):
    previous=[]
    for layer,indices in zip(net.memory_layers,removed,strict=True):
        old=layer.router
        previous.append(old)
        keep=np.setdiff1d(np.arange(len(layer.keys)),indices)
        assert len(keep)==len(layer.keys)-REMOVE
        layer.router=RestrictedRouter(old,keep)
    try:
        yield
    finally:
        for layer,router in zip(net.memory_layers,previous,strict=True):
            layer.router=router


@contextmanager
def turn_off(net):
    before = [l.gate.logit.detach().clone() for l in net.memory_layers]
    with torch.no_grad():
        for l in net.memory_layers:
            l.gate.logit.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for l,g in zip(net.memory_layers,before,strict=True):
                l.gate.logit.copy_(g)


def js(p,q):
    p,q = p/p.sum(),q/q.sum()
    mixed=.5*(p+q)
    def kl(a):
        yes=a>0
        return np.sum(a[yes]*(np.log(a[yes])-np.log(mixed[yes])))
    return float(.5*(kl(p)+kl(q)))


def run(fits,work,output):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    source=fits/"manifest.json"
    manifest=read(source)
    dev,dev_pins=material("development")
    test,test_pins=material("test")
    known={x for panels in manifest["heldout_hashes"].values() for panel in panels.values() for x in panel.values()}
    assert len(set(dev_pins.values())|set(test_pins.values()))==8
    assert not known.intersection(set(dev_pins.values())|set(test_pins.values()))
    work.mkdir(parents=True,exist_ok=True)
    receipts,matching={},{}
    for arm in ARMS:
        for seed in SEEDS:
            label=f"{arm}-{seed}"
            directory=fits/label
            receipt=read(directory/"outcome.json")
            assert receipt["manifest_sha256"]==file_hash(source)
            net=model(seed,arm,"cpu")
            phases={}
            k0,v0=None,None
            for age in AGES:
                path=directory/f"{age}.pt"
                checksum=file_hash(path)
                assert checksum==receipt["trace"][str(age)]["checkpoint_sha256"]
                payload=torch.load(path,map_location="cpu",weights_only=True)
                net.load_state_dict(payload["model"])
                keys=[l.keys.detach().numpy().copy() for l in net.memory_layers]
                vals=[l.experts.values.detach().numpy().copy() for l in net.memory_layers]
                if age==0:
                    k0,v0=keys,vals
                key_motion=[float(np.linalg.norm(x-y,axis=1).mean()) for x,y in zip(keys,k0,strict=True)]
                val_motion=[float(np.linalg.norm(x-y,axis=1).mean()) for x,y in zip(vals,v0,strict=True)]
                phases[str(age)]={"key_mean_motion":key_motion,"value_mean_motion":val_motion,
                     "gate_scale":[float(l.gate.scale.detach()) for l in net.memory_layers],
                     "routing":{task:routed(net,x) for task,(x,_) in zip(TASKS,dev,strict=True)},
                     "checkpoint_sha256":checksum}
                if arm=="K0":
                    assert not any(key_motion)
            all_tasks={}
            for j,(skill,(x,y)) in enumerate(zip(TASKS,test,strict=True)):
                stats=phases[str(AGES[-1])]["routing"][skill]
                important=[np.argsort(-np.asarray(layer["assignment_counts"]),kind="stable")[:REMOVE]
                           for layer in stats]
                base=loss(net,x,y)
                with discard(net,important):
                    treated=loss(net,x,y)
                with turn_off(net):
                    off=loss(net,x,y)
                random=np.random.default_rng(seed+81201+j)
                random_cost=[]
                for _ in range(RANDOM):
                    subset=[random.choice(len(l.keys),size=REMOVE,replace=False) for l in net.memory_layers]
                    with discard(net,subset):
                        random_cost.append(loss(net,x,y))
                control=np.mean(random_cost,axis=0)
                all_tasks[skill]={"intact_nll":float(base.mean()),"identities_removed":[p.tolist() for p in important],
                                  "disabled_minus_intact":(off-base).tolist(),"selected_minus_random":(treated-control).tolist(),
                                  "random_minus_intact":(control-base).tolist()}
            filename=work/f"ld-support-{label}.json"
            result={"arm":arm,"seed":seed,"phases":phases,"causal":all_tasks,
                    "source_sha256":file_hash(Path(__file__)),"fit_manifest_sha256":file_hash(source)}
            matching[label]=result
            write_json(filename,result)
            receipts[filename.stem]=file_hash(filename)

    rng=np.random.default_rng(804543)
    boot=rng.integers(PANEL,size=(10000,PANEL))
    def interval(x):
        return {"delta":float(x.mean()),"ci95":np.quantile(x.mean(0)[boot].mean(1),[.025,.975]).tolist(),
                "by_seed":x.mean(1).tolist()}
    summary={}
    for arm in ARMS:
        runs=[matching[f"{arm}-{s}"] for s in SEEDS]
        summary[arm]={}
        for age in map(str,AGES):
            spatial=[]
            for i in range(len(runs[0]["phases"][age]["key_mean_motion"])):
                cond=[]
                for r in runs:
                    task_mass=[np.asarray(r["phases"][age]["routing"][t][i]["routing_mass"]) for t in TASKS]
                    cond.extend(js(v,w) for j,v in enumerate(task_mass) for w in task_mass[j+1:])
                spatial.append(float(np.mean(cond)))
            summary[arm][age]={"phase_routing_js_in_nats":spatial,
                "key_mean_motion":[r["phases"][age]["key_mean_motion"] for r in runs],
                "value_mean_motion":[r["phases"][age]["value_mean_motion"] for r in runs]}
        summary[arm]["causal"]={skill:{metric:interval(np.asarray([r["causal"][skill][metric] for r in runs]))
                                     for metric in ("selected_minus_random","disabled_minus_intact","random_minus_intact")}
                                  for skill in TASKS}
    write_json(output,{"protocol":PROTOCOL,"split_pins":{"development":dev_pins,"test":test_pins},
                       "fit_manifest_sha256":file_hash(source),"device":"CPU","removed_supports_per_layer":REMOVE,
                       "test_rows_per_task":PANEL,"matched_random_subsets":RANDOM,"seed_conditioning":"three existing seed pairs",
                       "raw_sha256":receipts,"summary":summary})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("fits","work","output"):
        p.add_argument(field,type=Path)
    a=p.parse_args()
    run(a.fits,a.work,a.output)

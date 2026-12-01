#!/usr/bin/env python3
"""Test gradient-guided batch order with exact finite-multiset and placebo controls."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam_extended_acquisition import TASKS, SCALAR_HEAD, function_pool, generate, normalizer
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import OPTIONS, ROOT, SOURCE, WIDTH, bundle_hash, file_hash, model
from kam_mixed_rotary_replication import rotary
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld11-guided-curriculum-v1"
ARMS = ("K1","T1")
MODES = ("uniform","guided","permuted")
SEEDS = (1009121,1009131,1009153,1009169,1009177)
BATCH, STEPS, TASK_QUOTA = 72,3072,512
WINDOW_TASK_QUOTA = 16
PROBE_ITEMS = 12
PANEL = 1024
EPSILON = .15
WIDTHS = (48,80)
PROBE_SEED, CURVE_SEED, TEST_SEED = 1009181,1009193,1009213
TRACE = (0,96,288,576,1152,1920,3072)
SOURCES = (*SOURCE, "scripts/kam_guided_curriculum.py","scripts/kam_extended_acquisition.py",
           "scripts/kam_mixed_rotary_replication.py","scripts/kam_mixed_position_training.py",
           "kam/transformer/positional_controls.py")


def arrays(seed,width,split,n,pool,device=None):
    raw = generate(seed,split,n,width,pool)
    pins = {t:bundle_hash(*r) for t,r in zip(TASKS,raw,strict=True)}
    if device is None:
        return pins,raw
    values = [(torch.as_tensor(x,device=device,dtype=torch.long),
               torch.as_tensor(y,device=device,dtype=torch.float32 if t=="unseen-regression" else torch.long))
              for t,(x,y) in zip(TASKS,raw,strict=True)]
    return pins,values


def loss_of(logits, targets, task, scale, reduction="mean"):
    if task=="unseen-regression":
        square = (logits[:,SCALAR_HEAD]-targets).square()/scale
        return square.mean() if reduction=="mean" else square
    classes = 2 if task=="hidden-regime" else OPTIONS
    return cross_entropy(logits[:,:classes],targets,reduction=reduction)/np.log(classes)


def choose_order(rng,score,count):
    left = np.full(len(TASKS),count,dtype=np.int64)
    chosen = []
    priority = np.exp(np.asarray(score,dtype=float).clip(-3.,3.))
    for _ in range(count*len(TASKS)):
        random_prior = left/left.sum()
        model_prior = left*priority
        model_prior /= model_prior.sum()
        probs = EPSILON*random_prior+(1-EPSILON)*model_prior
        k = int(rng.choice(len(TASKS),p=probs))
        chosen.append((k,count-int(left[k])))
        left[k] -= 1
    assert not left.any()
    return chosen


def order_fixture():
    rng = np.random.default_rng(1009223)
    targets = set((a,b) for a in range(len(TASKS)) for b in range(8))
    for score in (np.zeros(len(TASKS)),np.arange(len(TASKS))*9):
        result = choose_order(rng,score,8)
        assert len(result)==len(set(result))==len(targets) and set(result)==targets
    probes = [0,1,2,3,4,5]
    assert sorted(np.random.default_rng(3).permutation(probes))==probes


def freeze(work):
    order_fixture()
    assert STEPS == TASK_QUOTA*len(TASKS) and TASK_QUOTA % WINDOW_TASK_QUOTA == 0
    pool = function_pool()
    heldout = {str(w):arrays(TEST_SEED,w,"test",PANEL,pool)[0] for w in WIDTHS}
    curve = {str(w):arrays(CURVE_SEED,w,"validation",256,pool)[0] for w in WIDTHS}
    probes = arrays(PROBE_SEED,80,"validation",TASK_QUOTA//WINDOW_TASK_QUOTA*PROBE_ITEMS,pool)[0]
    assert len(set(p for v in (*heldout.values(),*curve.values(),probes) for p in v.values()))==5*len(TASKS)
    net = [sum(p.numel() for p in model(SEEDS[0],a,"cpu").parameters()) for a in ARMS]
    assert abs(net[0]-net[1])/max(net)<.005
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json",{
        "protocol":PROTOCOL,"sources":{n:file_hash(ROOT/n) for n in SOURCES},
        "arms":ARMS,"seed_pairs":SEEDS,"tasks":TASKS,"steps":STEPS,"task_quota":TASK_QUOTA,
        "min_loss_gain":.02,"min_favorable_seeds":4,"primary_width":80,"panel_size":PANEL,
        "modes":MODES,"batch":BATCH,"widths":WIDTHS,"capture_steps":TRACE,
        "window_quota_per_task":WINDOW_TASK_QUOTA,"exploration_fraction":EPSILON,
        "train_width":WIDTH,"probe_width":80,"probe_items_per_skill_per_window":PROBE_ITEMS,
        "test_sha256":heldout,"curve_sha256":curve,"probe_sha256":probes,"regression_normalizer":normalizer(pool["fit"]),
        "optimizer":"AdamW lr=0.001, weight decay=.01, fused on L4",
        "loss":"each task normalized by its chance cross entropy, or by the regression training second moment",
        "guidance":"rank all first training batches using dot products with the evenly weighted disjoint development gradient at the start of each 96-step window",
        "placebo":"score exactly the same way and shuffle the six scores among tasks separately each window",
        "mixture":"choose within remaining task quotas with exploration, never omit or duplicate an optimization minibatch",
        "acceptance":"K1 guided minus each control at most -0.02 normalized macro loss on width 80, crossed bootstrap upper below zero and at least four favorable seeds",
    })


def validation_inputs(lock,device,pool):
    panels = {}
    for kind,seed,split,n in (("curve",CURVE_SEED,"validation",256),("test",TEST_SEED,"test",PANEL)):
        for w in WIDTHS:
            pins,heldout=arrays(seed,w,split,n,pool,device)
            assert pins==lock[f"{kind}_sha256"][str(w)]
            panels.setdefault(kind,{})[w] = heldout
    return panels


@torch.inference_mode()
def score(net,panels,scale,full):
    out={}
    for width,table in panels.items():
        for task,(x,y) in zip(TASKS,table,strict=True):
            z = torch.cat([net(row)[:,-1] for row in x.split(64)],dim=0)
            loss = loss_of(z,y,task,scale,"none").cpu().numpy()
            expected_loss = float(loss.mean())
            if task=="unseen-regression":
                metric = "nmse"
                quantity = loss
            else:
                metric = "accuracy"
                classes = 2 if task=="hidden-regime" else OPTIONS
                quantity = (z[:,:classes].argmax(dim=-1)==y).cpu().numpy()
            if full:
                row = {"normalized_loss":loss.tolist(), metric:quantity.tolist()}
            else:
                row = {"normalized_loss":expected_loss,metric:float(quantity.mean())}
            out.setdefault(str(width),{})[task]=row
    return out


def gradient_probe(net,params,training,probe_inputs,base,window,scale):
    def vector(loss):
        values = torch.autograd.grad(loss,params,allow_unused=False)
        return torch.cat([v.detach().reshape(-1).float() for v in values])

    dev = []
    for task,(x,y) in zip(TASKS,probe_inputs,strict=True):
        sl=slice(window*PROBE_ITEMS,(window+1)*PROBE_ITEMS)
        dev.append(loss_of(net(x[sl])[:,-1],y[sl],task,scale))
    goal_grad = vector(torch.stack(dev).mean())
    raw=[]
    for task,(x,y) in zip(TASKS,training,strict=True):
        grad = vector(loss_of(net(x[base])[:,-1],y[base],task,scale))
        raw.append(torch.dot(goal_grad,grad))
    scores=torch.stack(raw).cpu().numpy().astype(np.float64)
    assert np.isfinite(scores).all()
    sd=float(scores.std())
    return scores, (scores-scores.mean())/sd if sd>1e-15 else np.zeros_like(scores)


def fit(work,arm,seed,smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    f = work/"manifest.json"
    p = read(f)
    assert p["protocol"]==PROTOCOL and all(file_hash(ROOT/n)==h for n,h in p["sources"].items())
    device = "cpu" if smoke else "cuda"
    if not smoke:
        assert torch.cuda.get_device_name()=="NVIDIA L4"
    def sync():
        if not smoke:
            torch.cuda.synchronize()

    span, quota = (2,2) if smoke else (WINDOW_TASK_QUOTA,TASK_QUOTA)
    pool = function_pool()
    pins,rows=arrays(seed,WIDTH,"fit",quota*BATCH,pool,device)
    training = [(a.reshape(quota,BATCH,WIDTH),b.reshape(quota,BATCH)) for a,b in rows]
    probes_pin,probes = arrays(PROBE_SEED,80,"validation",TASK_QUOTA//WINDOW_TASK_QUOTA*PROBE_ITEMS,pool,device)
    assert probes_pin==p["probe_sha256"]
    ready = validation_inputs(p,device,pool)
    results={}
    for mode in MODES:
        net=model(seed,arm,device)
        rotary(net,device)
        params=tuple(x for x in net.parameters() if x.requires_grad)
        adam=torch.optim.AdamW(params,lr=.001,weight_decay=.01,fused=not smoke)
        rng=np.random.default_rng(seed+1009251)
        shuffle=np.random.default_rng(seed+1009271)
        order,diagnostics=[],[]
        coverage=np.zeros(len(TASKS),dtype=np.int64)
        probe_seconds=optimizer_seconds=diag_seconds=0.
        trace={}
        scale=p["regression_normalizer"]
        tick=0
        for window,base in enumerate(range(0,quota,span)):
            if tick in TRACE:
                sync()
                start=perf_counter()
                trace[str(tick)]=score(net,ready["curve"],scale,False)
                diag_seconds+=perf_counter()-start
            sync()
            start=perf_counter()
            if mode=="uniform":
                raw=np.zeros(len(TASKS))
                weighted=raw
            else:
                raw,weighted=gradient_probe(net,params,training,probes,base,window,scale)
                if mode=="permuted":
                    weighted=shuffle.permutation(weighted)
            jobs=choose_order(rng,weighted,span)
            sync()
            probe_seconds += perf_counter()-start
            diagnostics.append({"gradient_dot_products":raw.tolist(),"used_scores":weighted.tolist(),
                                "first_twelve_tasks":[TASKS[i] for i,_ in jobs[:12]]})
            start=perf_counter()
            for k,offset in jobs:
                i=base+offset
                x,y=training[k]
                adam.zero_grad(set_to_none=True)
                loss=loss_of(net(x[i])[:,-1],y[i],TASKS[k],scale)
                loss.backward()
                adam.step()
                coverage[k]+=1
                order.append((k,i))
            sync()
            optimizer_seconds+=perf_counter()-start
            tick+=len(jobs)
        order_numeric=np.asarray(order,dtype="<i4")
        assert np.array_equal(np.sort(order_numeric[:,0]*quota+order_numeric[:,1]),np.arange(quota*len(TASKS)))
        assert np.array_equal(coverage,np.full(len(TASKS),quota))
        sync()
        start=perf_counter()
        trace[str(tick)]=score(net,ready["curve"],scale,False)
        final=score(net,ready["test"],scale,True)
        diag_seconds+=perf_counter()-start
        results[mode]={
            "steps":tick,"optimizer_seconds":optimizer_seconds,"probe_seconds":probe_seconds,
            "diagnostic_seconds":diag_seconds,"order_sha256":sha256(order_numeric.tobytes()).hexdigest(),
            "coverage":dict(zip(TASKS,map(int,coverage),strict=True)),"same_multiset":True,
            "update_order":order_numeric.tolist(),
            "probe_stats":diagnostics,"final":final,"trace":trace,
        }
    out=f"{'smoke-' if smoke else ''}ld-guided-{arm}-{seed}"
    write_json(work/f"{out}.json",{
        "protocol":PROTOCOL,"manifest_sha256":file_hash(f),"arm":arm,"seed":seed,
        "gpu":None if smoke else torch.cuda.get_device_name(),"torch":str(torch.__version__),
        "parameter_count":sum(x.numel() for x in net.parameters()),
        "training_sha256":pins,"modes":results,
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","fit","smoke"))
    p.add_argument("work",type=Path)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work)
    else:
        fit(a.work,a.arm,a.seed,a.phase=="smoke")

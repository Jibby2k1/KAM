#!/usr/bin/env python3
"""Separate label sampling from learning to approximate the exact Bayesian predictive row."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from kam.data.markov_counterfactuals import js,last_posterior,triple
from kam.data.markov_induction import episodes,posterior_predictive
from kam_learning_dynamics_markov import BATCH,STATES,WIDTH,construct,hash_file,make_batch,optimizer,save,synchronize
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL="kam-ld04-posterior-supervision-v1"
SEEDS=(572201,572233,572261)
TEST_SEED=572309
ARMS=("T0","K1")
OBJECTIVES=("sampled","posterior")
AGES=(0,1,2,4,8,16,32,64,128,192,256,384,512,768,1024,1536,2048,3072,4096)
STEPS=4096
N=256
PRIOR=np.full((STATES,STATES),.5)


def holdout(kind):
    data=episodes(split=kind,seed=TEST_SEED,batch=0,rows=N,states=STATES,width=128,concentration=.5)
    return data,posterior_predictive(data.symbols[:,:-1],PRIOR)


def counterfactuals():
    data=episodes(split="shifted-test",seed=TEST_SEED,batch=8,rows=4*N,states=STATES,width=128,concentration=.5)
    rng=np.random.default_rng(TEST_SEED)
    selected=[]
    identities=[]
    for x,h in zip(data.symbols[:,:-1],data.matrix_ids(),strict=True):
        comparison=triple(x,STATES,16,rng)
        if comparison is not None:
            identities.append(h)
            selected.append(comparison)
        if len(selected)==N:
            break
    assert len(selected)==N
    return np.stack(selected),identities


def lock(work):
    c,ids=counterfactuals()
    identity={k:list(holdout(k)[0].matrix_ids()) for k in ("validation","test")}
    identity["counterfactual"]=ids
    assert len(set(sum(identity.values(),[])))==3*N
    write_json(work/"ld-posterior-manifest.json",{"protocol":PROTOCOL,"source_sha256":hash_file(Path(__file__)),
               "seeds":SEEDS,"ages":AGES,"arms":ARMS,"objectives":OBJECTIVES,"matrix_ids":identity,
               "counterfactual_sha256":sha256(c.astype("<i8",copy=False).tobytes()).hexdigest(),
               "steps":STEPS,"targets":STEPS*BATCH*WIDTH,"primary_minimum_nats":.02})


def score(model,material):
    data,prior=material
    tokens=torch.as_tensor(data.symbols[:,:-1],device="cuda")
    with torch.inference_mode():
        model.eval()
        values=model(tokens)[:,[63,127]].double().log_softmax(-1).cpu().numpy()
    return {str(width):{"kl":(prior[:,width-1]*(np.log(prior[:,width-1])-values[:,i])).sum(-1).tolist(),
                        "accuracy":float((values[:,i].argmax(-1)==data.symbols[:,width]).mean()),
                        "nll":float(-values[np.arange(len(tokens)),i,data.symbols[:,width]].mean())}
            for i,width in enumerate((64,128))}


def score_counterfactuals(model,tests):
    with torch.inference_mode():
        model.eval()
        flat=torch.as_tensor(tests.reshape(-1,128),device="cuda")
        scores=np.concatenate([model(x)[:,-1].double().log_softmax(-1).cpu().numpy() for x in flat.split(128)])
    lp=scores.reshape(N,3,STATES)
    p=np.exp(lp)
    q=np.stack([last_posterior(tests[:,i],STATES) for i in range(3)],axis=1)
    assert np.array_equal(q[:,0],q[:,1])
    actual=lp[:,2]-lp[:,0]
    expected=np.log(q[:,2])-np.log(q[:,0])
    projection=(actual*expected).sum(-1)/np.square(expected).sum(-1)
    return {"count_response_projection":projection.tolist(),"invariant_count_order_js":js(p[:,0],p[:,1]).tolist()}


def run(work,seed):
    manifest=work/"ld-posterior-manifest.json"
    plan=read(manifest)
    assert plan["protocol"]==PROTOCOL and plan["source_sha256"]==hash_file(Path(__file__))
    assert plan["seeds"]==list(SEEDS) and plan["steps"]==STEPS
    material={k:holdout(k) for k in ("validation","test")}
    counter,ids=counterfactuals()
    assert all(list(v[0].matrix_ids())==plan["matrix_ids"][k] for k,v in material.items())
    assert ids==plan["matrix_ids"]["counterfactual"]
    assert sha256(counter.astype("<i8",copy=False).tobytes()).hexdigest()==plan["counterfactual_sha256"]
    excluded=set(sum(plan["matrix_ids"].values(),[]))
    device=torch.device("cuda")
    outcomes={}
    for arm,dimension in product(ARMS,OBJECTIVES):
        mode=f"{arm}-{dimension}"
        stage=work/"snapshots"/f"{seed}-{mode}"
        stage.mkdir(parents=True,exist_ok=True)
        model=construct(seed,arm,device)
        adam=optimizer(model,device)
        token_pin=sha256()
        matrices=set()
        trace={}
        total_model=0.
        total_label=0.
        torch.cuda.reset_peak_memory_stats()
        for step in range(STEPS+1):
            if step:
                inputs,batch=make_batch(seed,step-1,device)
                pin=set(batch.matrix_ids())
                assert not pin & (matrices|excluded) and len(pin)==BATCH
                matrices.update(pin)
                token_pin.update(batch.symbols.astype("<i8",copy=False).tobytes())
                start=perf_counter()
                teacher=None
                if dimension=="posterior":
                    # The learner sees exactly the same prefix as in sampled CE.
                    predicted=posterior_predictive(batch.symbols[:,:-1],PRIOR)
                    teacher=torch.as_tensor(predicted,dtype=torch.float32,device=device)
                synchronize(device)
                total_label+=perf_counter()-start
                start=perf_counter()
                model.train()
                adam.zero_grad(set_to_none=True)
                out=model(inputs[:,:-1])
                if teacher is None:
                    objective=cross_entropy(out.reshape(-1,STATES),inputs[:,1:].reshape(-1))
                else:
                    objective=-(teacher*out.log_softmax(-1)).sum(-1).mean()
                objective.backward()
                adam.step()
                synchronize(device)
                total_model+=perf_counter()-start
            if step in AGES:
                valid=score(model,material["validation"])
                point={"kl_validation":{k:float(np.mean(v["kl"])) for k,v in valid.items()},
                       "snapshot":save(stage,f"{step}.pt",model,adam,step),
                       "sampled_or_soft_training_ce":float(objective.detach()) if step else None,
                       "elapsed_forward_backward_s":total_model,"label_seconds":total_label}
                if step==STEPS:
                    point["heldout"]=score(model,material["test"])
                    point["counterfactual"]=score_counterfactuals(model,counter)
                trace[str(step)]=point
        outcomes[mode]={"trace":trace,"peak_bytes":torch.cuda.max_memory_allocated(),
                        "parameters":sum(p.numel() for p in model.parameters()),"exposure_sha256":token_pin.hexdigest()}
        print(seed,mode,total_model,total_label,flush=True)
    assert len({r["exposure_sha256"] for r in outcomes.values()})==1
    write_json(work/f"ld-posterior-{seed}.json",{"protocol":PROTOCOL,"manifest_sha256":hash_file(manifest),"seed":seed,
               "source_sha256":plan["source_sha256"],"gpu":torch.cuda.get_device_name(),
               "torch":str(torch.__version__),"numpy":np.__version__,"outcomes":outcomes})


def summarize(work,output):
    manifest=work/"ld-posterior-manifest.json"
    plan=read(manifest)
    assert plan["protocol"]==PROTOCOL and plan["source_sha256"]==hash_file(Path(__file__))
    raw={manifest.stem:hash_file(manifest)}
    runs=[]
    for seed in SEEDS:
        path=work/f"ld-posterior-{seed}.json"
        r=read(path)
        assert r["seed"]==seed and r["manifest_sha256"]==hash_file(manifest)
        assert r["source_sha256"]==plan["source_sha256"] and r["protocol"]==PROTOCOL
        assert len({x["exposure_sha256"] for x in r["outcomes"].values()})==1
        runs.append(r["outcomes"])
        raw[path.stem]=hash_file(path)
    draws=np.random.default_rng(TEST_SEED).integers(N,size=(10000,N))

    def stats(x):
        assert x.shape==(3,N)
        return {"mean":float(x.mean()),"seed_means":x.mean(axis=1).tolist(),
                "paired95":np.quantile(x.mean(axis=0)[draws].mean(axis=1),(.025,.975)).tolist()}

    values={}
    for arm in ARMS:
        records={}
        for w in ("64","128"):
            a,b=(np.stack([r[f"{arm}-{o}"]["trace"][str(STEPS)]["heldout"][w]["kl"] for r in runs])
                 for o in OBJECTIVES)
            records[w]={"sampled":stats(a),"posterior":stats(b),"change":stats(b-a)}
        for m in ("count_response_projection","invariant_count_order_js"):
            records[m]={o:stats(np.stack([r[f"{arm}-{o}"]["trace"][str(STEPS)]["counterfactual"][m] for r in runs]))
                        for o in OBJECTIVES}
        p=records["128"]["change"]
        records["passed"]=p["mean"]<=-.02 and p["paired95"][1]<0 and sum(x<0 for x in p["seed_means"])>=2
        values[arm]=records
    contrasts={}
    for w in ("64","128"):
        d={}
        for o in OBJECTIVES:
            a,b=(np.stack([r[f"{arm}-{o}"]["trace"][str(STEPS)]["heldout"][w]["kl"] for r in runs]) for arm in ARMS)
            d[o]=(b-a)
        contrasts[w]={"sampled_K1_minus_T0":stats(d["sampled"]),"posterior_K1_minus_T0":stats(d["posterior"]),
                      "architecture_by_objective":stats(d["posterior"]-d["sampled"])}
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"results":values,"contrasts":contrasts,
                       "resources":[{k:{**{i:x[i] for i in ("parameters","peak_bytes")},
                                         **{i:x["trace"][str(STEPS)][i] for i in ("elapsed_forward_backward_s","label_seconds")}}
                                     for k,x in run.items()} for run in runs]})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.phase=="freeze":
        lock(a.work)
    elif a.phase=="run":
        assert a.seed in SEEDS
        torch.set_float32_matmul_precision("highest")
        torch.use_deterministic_algorithms(True)
        run(a.work,a.seed)
    else:
        assert a.output
        summarize(a.work,a.output)

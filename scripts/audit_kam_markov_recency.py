#!/usr/bin/env python3
"""Measure sensitivity to sequence order versus sufficient transition counts."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import torch

from kam.data import markov_counterfactuals
from kam.data.markov_counterfactuals import js, last_posterior, triple
from kam.data.markov_induction import episodes
from kam_learning_dynamics_markov import ARMS, SEEDS, STATES, construct, hash_file
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld04-sufficient-transition-counterfactual-v1"
PANEL_SEED = 571479
AGES = (16,64,256,1024)
WIDTHS = (64,128)
SIZE = 256
SUFFIX = 16
WINDOWS = (4,8,16,24,32,48,64,96,128)


def freeze(work,parent):
    source=parent/"ld-markov-manifest.json"
    ready=parent/"ld-markov-smoke.json"
    samples, public={}, {}
    previously_used=set(read(source)["evaluation"]["validation_matrix_sha256"])
    checkpoints={}
    for s,m in product(SEEDS,ARMS):
        field=f"{s}-{m}"
        path=parent/f"ld-markov-{field}.json"
        item=read(path)
        assert item["manifest_sha256"]==hash_file(source)
        previously_used |= {j for q in item["test"].values() for j in q["matrix_sha256"]}
        checkpoints[field]={"receipt":hash_file(path),
                            "snapshots":{str(t["step"]):t["snapshot_sha256"] for t in item["validation"] if t["step"] in AGES}}
    for w in WIDTHS:
        label=str(w)
        development=episodes(split="validation",seed=PANEL_SEED,batch=w,rows=SIZE,states=STATES,width=w,concentration=.5)
        independent=episodes(split="test",seed=PANEL_SEED,batch=w,rows=SIZE*4,states=STATES,width=w,concentration=.5)
        rng=np.random.default_rng(PANEL_SEED+w)
        selected,ids=[],[]
        assert not previously_used & set(development.matrix_ids()+independent.matrix_ids())
        for row,h in zip(independent.symbols[:,:-1],independent.matrix_ids(),strict=True):
            pair=triple(row,STATES,SUFFIX,rng)
            if pair is not None:
                ids.append(h)
                selected.append(pair)
            if len(selected)==SIZE:
                break
        assert len(selected)==SIZE
        dev=development.symbols[:,:-1]
        selected=np.stack(selected)
        for n,p in (("development",dev),("test",selected)):
            name=f"{n}-{w}"
            samples[name]=p
            public[name]={"array_sha256":sha256(p.astype("<i8",copy=False).tobytes()).hexdigest(),
                          "matrix_ids":list(development.matrix_ids()) if n=="development" else ids}
        previously_used.update(development.matrix_ids()+tuple(ids))
    inputs=work/"ld-recency-inputs.npz"
    np.savez_compressed(inputs,**samples)
    write_json(work/"ld-recency-manifest.json", {"protocol":PROTOCOL,"source_sha256":hash_file(Path(__file__)),
               "generator_sha256":hash_file(Path(markov_counterfactuals.__file__)),
               "parent":{p.stem:hash_file(p) for p in (source,ready)},"source_shapes":public,
               "input_sha256":hash_file(inputs),"seed":PANEL_SEED,"ages":AGES,"suffix":SUFFIX,
               "checkpoints":checkpoints})


def scores(model,rows):
    device=next(model.parameters()).device
    out=[]
    for i in range(0,len(rows),128):
        tokens=torch.as_tensor(rows[i:i+128],device=device)
        out.append(model(tokens)[:,-1].double().log_softmax(-1).cpu().numpy())
    return np.concatenate(out)


def measure(logits, test, estimated, window):
    p=np.exp(logits)
    expected=np.stack([last_posterior(test[:,i],STATES) for i in range(3)],axis=1)
    assert np.array_equal(expected[:,0],expected[:,1])
    common, orderly, changed = p.transpose(1,0,2)
    a,b,c = logits.transpose(1,0,2)
    oracle_log=np.log(expected)
    perturbation=oracle_log[:,2]-oracle_log[:,0]
    signed=c-a
    numerator=(signed*perturbation).sum(axis=1)
    denominator=np.square(perturbation).sum(axis=1)
    assert np.all(denominator>0)
    return {"order_js":js(common,orderly).tolist(),"count_js":js(common,changed).tolist(),
            "oracle_count_js":js(expected[:,0],expected[:,2]).tolist(),
            "response_projection":(numerator/denominator).tolist(),
            "response_cosine":(numerator/np.maximum(1e-12,np.sqrt(denominator*np.square(signed).sum(axis=1)))).tolist(),
            "full_posterior_kl":((expected[:,0]*(oracle_log[:,0]-a)).sum(axis=-1)).tolist(),
            "short_window_residual":((estimated*(np.log(estimated)-a)).sum(axis=-1)).tolist(),
            "dev_selected_window":window}


def run(work,parent,seed):
    path=work/"ld-recency-manifest.json"
    plan=read(path)
    assert plan["source_sha256"]==hash_file(Path(__file__)) and plan["protocol"]==PROTOCOL
    assert plan["generator_sha256"]==hash_file(Path(markov_counterfactuals.__file__))
    for name,digest in plan["parent"].items():
        assert hash_file(parent/f"{name}.json")==digest
    data=work/"ld-recency-inputs.npz"
    assert hash_file(data)==plan["input_sha256"]
    ready=read(parent/"ld-markov-smoke.json")
    assert torch.cuda.get_device_name()==ready["gpu"] and str(torch.__version__)==ready["torch"]
    panels=np.load(data,allow_pickle=False)
    observations={}
    with torch.inference_mode():
        for arm in ARMS:
            label=f"{seed}-{arm}"
            locked=plan["checkpoints"][label]
            assert hash_file(parent/f"ld-markov-{label}.json")==locked["receipt"]
            model=construct(seed,arm,torch.device("cuda")).eval()
            for age in AGES:
                artifact=parent/"snapshots"/label/f"{age}.pt"
                assert hash_file(artifact)==locked["snapshots"][str(age)]
                model.load_state_dict(torch.load(artifact,map_location="cpu",weights_only=True)["model"])
                cells={}
                for wid in WIDTHS:
                    dev=panels[f"development-{wid}"]
                    test=panels[f"test-{wid}"]
                    assert dev.shape == (SIZE,wid) and test.shape == (SIZE,3,wid)
                    logits=scores(model,dev)
                    controls={w:last_posterior(dev[:,-w:],STATES) for w in WINDOWS if w<=wid}
                    calibration={w:float(js(np.exp(logits),q).mean()) for w,q in controls.items()}
                    selected=min(calibration,key=lambda w:(calibration[w],-w))
                    expected=last_posterior(test[:,0,-selected:],STATES)
                    v=measure(scores(model,test.reshape(-1,wid)).reshape(SIZE,3,STATES),test,expected,selected)
                    cells[str(wid)]={**v,"dev_js":calibration}
                observations.setdefault(arm,{})[str(age)]=cells
    write_json(work/f"ld-recency-{seed}.json", {"protocol":PROTOCOL,"source_sha256":plan["source_sha256"],
               "manifest_sha256":hash_file(path),"seed":seed,"observations":observations})


def report(work, output):
    path=work/"ld-recency-manifest.json"
    plan=read(path)
    assert plan["source_sha256"]==hash_file(Path(__file__)) and plan["protocol"]==PROTOCOL
    raw={path.stem:hash_file(path)}
    runs=[]
    for seed in SEEDS:
        q=work/f"ld-recency-{seed}.json"
        rec=read(q)
        assert rec["seed"]==seed and rec["manifest_sha256"]==hash_file(path)
        assert rec["source_sha256"]==plan["source_sha256"]
        runs.append(rec["observations"])
        raw[q.stem]=hash_file(q)
    draws=np.random.default_rng(PANEL_SEED).integers(SIZE,size=(10000,SIZE))
    summary={}
    for arm,a,w in product(ARMS,map(str,AGES),map(str,WIDTHS)):
        rows=[prod[arm][a][w] for prod in runs]
        dist={}
        for m in ("order_js","count_js","oracle_count_js","response_projection","response_cosine",
                  "full_posterior_kl","short_window_residual"):
            e=np.stack([r[m] for r in rows])
            assert e.shape==(3,SIZE) and np.isfinite(e).all()
            dist[m]={"mean":float(e.mean()),"episode95":np.quantile(e.mean(axis=0)[draws].mean(axis=1),(.025,.975)).tolist(),
                     "per_seed":e.mean(axis=1).tolist()}
        cell={"metrics":dist,"best_dev_windows":[r["dev_selected_window"] for r in rows]}
        cell["count_use_gate"]=(dist["order_js"]["episode95"][1]<=.01 and
                                .75<=dist["response_projection"]["mean"]<=1.25 and
                                dist["response_cosine"]["mean"]>=.6)
        summary.setdefault(arm,{}).setdefault(a,{})[w]=cell
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"seeds":SEEDS,"heldout_groups_per_width":SIZE,"results":summary})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.target)
    elif a.phase=="run":
        assert a.seed in SEEDS
        torch.set_float32_matmul_precision("highest")
        run(a.work,a.target,a.seed)
    else:
        report(a.work,a.target)

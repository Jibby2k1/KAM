"""Matched proper-loss and record-KL fits for short and full causal views."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer
import torch

import probe
import score_states
from probe import materialize, numpy_data, outcome, sha, sources, summarize
from score_states import centered

STATUS = "opened source commissioning"
PANELS = ("dev", "england", "vanloon", "washington")
MODELS = ("lexical", "full", "short", "shared", "stable", "product")
VIEWS = ("full", "short")
SEEDS = (881431, 881449, 881461)
STEPS = (0, 20, 60, 120, 240)
COEFFICIENTS = 10


def cp(data, family, view):
    if family in ("lexical","product"):
        return data["matrices"][family]
    return data["matrices"][view]


def data_for(name, parent, context, work, tokenizer, embeddings):
    common = parent/"common-pretrained-identity"
    cross = parent/"gate-factorial"
    joint = parent/"retained-joint"
    capture_dir = common/"seed-881431"
    held = json.loads((common/"held-source.json").read_text())
    held_capture = json.loads((capture_dir/"held.json").read_text())
    dev_receipt = json.loads((joint/"fit-source.json").read_text())
    dev_capture = json.loads((cross/"pretrained-capture.json").read_text())
    dev = name=="dev"
    tape = numpy_data((joint if dev else common)/f"{name}.npz",
                      (dev_receipt if dev else held)["domains"][name]["sha256"])
    raw = numpy_data(cross/"pretrained-dev.npz" if dev else capture_dir/f"held-{name}.npz",
                     (dev_capture if dev else held_capture)["domains"][name]["sha256"])
    if not dev:
        np.testing.assert_array_equal(np.repeat(tape["groups"],64),raw["groups"])
    logp = raw["logp"] if dev else -raw["initial_plain"]
    local = np.exp(logp.astype(np.float64).reshape(-1,64))
    d = materialize(tape,local,sources(parent,name,tokenizer,held),embeddings)
    receipt = work/f"capture-{name}.json"
    rec = json.loads(receipt.read_text())
    inp = json.loads((work/"input-receipt.json").read_text())
    lock = json.loads((work/"LOCK.json").read_text())
    assert rec["capture"]==lock["capture"] and rec["lock"]==sha(work/"LOCK.json")
    assert rec["input"]==inp["domains"][name]["sha256"]
    states = numpy_data(work/f"capture-{name}.npz",rec["sha256"])
    for a,b in (("row","row"),("step","step"),("mask","mask")):
        np.testing.assert_array_equal(states[a],d[b])
    previous=json.loads((context/f"features-{name}.json").read_text())
    full=numpy_data(context/f"features-{name}.npz",previous["sha256"])["keys"].astype(np.float64)
    parity=float(np.max(np.abs(states["full"]-full)))
    assert parity<2e-5, parity
    short=states["both6"].astype(np.float64)
    product=full-states["query6"].astype(np.float64)-states["key6"].astype(np.float64)+short
    np.testing.assert_allclose(product[...,0],0.,rtol=0,atol=3e-6)
    zero=np.zeros_like(full[...,1:])
    converted = {tag: np.concatenate([d["x"],value],axis=-1) for tag,value in [
        ("lexical",zero),("full",centered(full[...,1:],d["mask"])),
        ("short",centered(short[...,1:],d["mask"])),("product",centered(product[...,1:],d["mask"]))]}
    return {**d,"matrices":converted,"parity":parity,"receipt":sha(receipt)}


def all_views(data, indices):
    use=(("lexical","lexical"),("full","full"),("short","short"),
         ("full","short"),("full","short"),("product","product"))
    return torch.from_numpy(np.stack([np.stack([data["matrices"][v][indices] for v in pair]) for pair in use]))


def train(data, indices, seed):
    features=all_views(data,indices)
    pri=torch.from_numpy(data["scores"][indices])
    mask=torch.from_numpy(data["mask"][indices])
    right=torch.from_numpy(data["right"][indices])
    base=torch.from_numpy(data["base"][indices])
    gate=torch.from_numpy(data["gate"][indices])
    penalty=torch.tensor([0.,0.,0.,0.,.10,0.],dtype=torch.float64)
    weigh=torch.zeros((len(MODELS),COEFFICIENTS),dtype=torch.float64,requires_grad=True)
    optimizer=torch.optim.Adam([weigh],lr=.04)
    rng=np.random.default_rng(seed)
    order=rng.permutation(len(indices))
    cursor, exposure=0,0
    history={}
    for step in range(STEPS[-1]+1):
        if step in STEPS:
            history[str(step)]={"weights":weigh.detach().numpy().copy().tolist(),"targets":exposure}
        if step==STEPS[-1]:
            break
        if cursor>=len(order):
            order=rng.permutation(len(indices))
            cursor=0
        ix=order[cursor:cursor+128]
        assert len(np.unique(ix))==len(ix) and len(ix)>0
        cursor+=len(ix)
        exposure+=len(ix)
        x=features[:,:,ix]
        resid=2*torch.tanh(torch.einsum("avbkd,ad->avbk",x,weigh))
        scores=(pri[ix]+resid).masked_fill(~mask[ix],-10000.)
        logq=scores.log_softmax(-1)
        dist=logq.exp()
        mass=(dist*right[ix]).sum(-1)
        pred=base[ix]+gate[ix]*mass
        nll=-pred.log().mean((1,2))
        # Half Jeffrey divergence on each finite set of compatible records.
        skl=.5*((dist[:,0]-dist[:,1])*(logq[:,0]-logq[:,1])).sum(-1).mean(-1)
        norm=weigh.square().mean(-1)
        loss=(nll+penalty*skl+.01*norm).sum()
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return history


def state_weights(history, step, arm):
    return np.asarray(history[str(step)]["weights"][MODELS.index(arm)])


def final_features(data, arm, view, sham=False):
    x=cp(data,arm,view)
    if not sham:
        return x
    x=x.copy()
    for row, valid in enumerate(data["mask"]):
        ix=np.flatnonzero(valid)
        x[row,ix,-3:]=x[row,np.roll(ix,1),-3:]
    return x


def prediction(data, rows, history, step, arm, view, sham=False):
    return outcome(state_weights(history,step,arm),final_features(data,arm,view,sham),data,rows)


def distribution(data, history, step, arm, view, ix):
    x=cp(data,arm,view)[ix]
    w=state_weights(history,step,arm)
    score=np.where(data["mask"][ix],data["scores"][ix]+2*np.tanh(x@w),-10000.)
    prob=np.exp(score-score.max(1,keepdims=True))
    return prob/prob.sum(1,keepdims=True)


def skl(data, history, step, arm, ix):
    if arm not in ("shared","stable","full","short"):
        return np.zeros(len(ix))
    a,b=(distribution(data,history,step,arm,k,ix) for k in VIEWS)
    safe_a=np.where(data["mask"][ix],a,1.)
    safe_b=np.where(data["mask"][ix],b,1.)
    z=.5*((safe_a-safe_b)*(np.log(safe_a)-np.log(safe_b))).sum(-1)
    assert (z>=-1e-14).all()
    return z


def evaluate(data, histories, folds, include_sham):
    ix=np.arange(len(data["row"]))
    cases=[(m,k) for m in MODELS for k in VIEWS]
    stats={}
    for step in STEPS:
        predictions={}
        kl={}
        for arm,view in cases:
            tag=f"{arm}_{view}"
            pred=np.empty((len(ix),3))
            js=np.empty(len(ix))
            for h,idx in zip(histories,folds):
                pred[idx]=prediction(data,idx,h,step,arm,view)
                js[idx]=skl(data,h,step,arm,idx)
            predictions[tag]=pred
            kl[tag]=float(js.mean())
        if include_sham and step==STEPS[-1]:
            for arm,view in (("short","short"),("full","full"),("stable","short"),("stable","full")):
                tag=f"{arm}_{view}_sham"
                pred=np.empty((len(ix),3))
                for h,idx in zip(histories,folds):
                    pred[idx]=prediction(data,idx,h,step,arm,view,True)
                predictions[tag]=pred
        predictions["fixed"]=outcome(np.zeros(COEFFICIENTS),data["matrices"]["lexical"],data,ix)
        x=summarize(data,predictions)
        if step==STEPS[-1]:
            final=x
        stats[str(step)]={"nll":{k:v["nll"] for k,v in x["arms"].items()},"symmetric_kl":kl}
    return final,stats


def effect(reports, panels, target, reference):
    rng=np.random.default_rng(400122)
    sums,counts=np.zeros(10000),np.zeros(10000)
    by=np.zeros(len(SEEDS))
    n=0
    for name in panels:
        score=[reports[s][name]["arms"] for s in SEEDS]
        groups=sorted(score[0]["fixed"]["groups"])
        counts_g=np.array([score[0]["fixed"]["groups"][g][0] for g in groups])
        delta=np.array([[sum(a[q]["groups"][g][1] for q in target)/len(target)
                         -sum(a[q]["groups"][g][1] for q in reference)/len(reference)
                         for g in groups] for a in score])
        draw=rng.integers(len(groups),size=(len(sums),len(groups)))
        counts+=counts_g[draw].sum(-1)
        sums+=delta.mean(0)[draw].sum(-1)
        by+=delta.sum(-1)
        n+=counts_g.sum()
    return dict(gain=float(by.mean()/n),by_seed=(by/n).tolist(),ci95=np.quantile(sums/counts,[.025,.975]).tolist())


def contrasts(reports):
    specs={name:((target,),(ref,)) for name,target,ref in (
        ("short_over_lexical","short_short","lexical_short"),("full_over_lexical","full_full","lexical_full"),
        ("short_over_full","short_short","full_full"),("full_at_short_over_lexical","full_short","lexical_short"),
        ("product_over_lexical","product_full","lexical_full"),
        ("short_over_sham","short_short","short_short_sham"),("full_over_sham","full_full","full_full_sham"),
        ("stable_full_over_lexical","stable_full","lexical_full"),("stable_short_over_lexical","stable_short","lexical_short"),
        ("stable_full_over_shared","stable_full","shared_full"),("stable_short_over_shared","stable_short","shared_short"))}
    specs["stable_mean_over_shared"]=(("stable_full","stable_short"),("shared_full","shared_short"))
    sections={"dev":["dev"],"england":["england"],"books":["vanloon","washington"]}
    return {label:{k:effect(reports,panel,*spec) for k,spec in specs.items()} for label,panel in sections.items()}


def decide(d):
    def practical(key):
        r=d["dev"][key]
        return r["gain"]>=.00025 and r["ci95"][0]>0 and min(r["by_seed"])>0
    def opened(key):
        return all(d[k][key]["gain"]>=0 for k in ("england","books"))
    stable=(practical("stable_mean_over_shared")
            and all(d["dev"][f"stable_{v}_over_lexical"]["gain"]>0 for v in VIEWS)
            and min(d["dev"][f"stable_{v}_over_shared"]["gain"] for v in VIEWS)>=-.00025)
    return {
        "short":practical("short_over_lexical") and opened("short_over_lexical")
                and d["dev"]["short_over_full"]["ci95"][0]>=-.00025
                and d["dev"]["short_over_sham"]["gain"]>0,
        "full":practical("full_over_lexical") and opened("full_over_lexical")
               and d["dev"]["full_over_sham"]["gain"]>0,
        "shared_stability":stable,
    }


def fit_history(parent, context, work, tokenizer, embeddings):
    dev=data_for("dev",parent,context,work,tokenizer,embeddings)
    names=sorted(set(dev["all_groups"].ravel()),
                 key=lambda g:hashlib.sha256(f"context-fold-29186:{g}".encode()).hexdigest())
    split={str(g):i%5 for i,g in enumerate(names)}
    assert len(names)==46
    rows=np.arange(len(dev["row"]))
    matches=[rows[np.array([split[g]==f for g in dev["group"]])] for f in range(5)]
    assert sorted(np.concatenate(matches).tolist())==rows.tolist()
    out={}
    for seed in SEEDS:
        out[seed]={"folds":[train(dev,np.setdiff1d(rows,ix),seed) for ix in matches],
                   "all":train(dev,rows,seed)}
    return {"status":STATUS,"protocol":sha(work/"PROTOCOL.md"),"code":sha(Path(__file__)),
            "train_feature_receipt":dev["receipt"],"groups":split,"seeds":out}


def run(parent, context, work):
    lock=json.loads((work/"LOCK.json").read_text())
    assert lock["protocol"]==sha(work/"PROTOCOL.md")
    assert lock["score_code"]==sha(Path(score_states.__file__)) and lock["read_code"]==sha(Path(probe.__file__))
    model=parent/"subword-occurrence-write/model"
    pinned=json.loads((context/"fresh/fit-lock.json").read_text())
    assert sha(model/"tokenizer.json")==pinned["tokenizer"] and sha(model/"model.safetensors")==pinned["model_weights"]
    tokenizer=Tokenizer.from_file(str(model/"tokenizer.json"))
    embeddings=load_file(model/"model.safetensors")["transformer.wte.weight"]
    fitfile=work/"fit-lock.json"
    if not fitfile.exists():
        fit=fit_history(parent,context,work,tokenizer,embeddings)
        fitfile.write_text(json.dumps(fit,sort_keys=True,indent=2)+"\n")
    fit=json.loads(fitfile.read_text())
    assert fit["protocol"]==sha(work/"PROTOCOL.md") and fit["code"]==sha(Path(__file__))
    reports, history = ({s:{} for s in SEEDS} for _ in range(2))
    inputs={}
    for name in PANELS:
        data=data_for(name,parent,context,work,tokenizer,embeddings)
        inputs[name]={"feature_receipt":data["receipt"],"full_recapture_max_abs":data["parity"]}
        if name=="dev":
            assert data["receipt"]==fit["train_feature_receipt"]
            folds=[np.flatnonzero([fit["groups"][g]==f for g in data["group"]]) for f in range(5)]
        else:
            folds=[np.arange(len(data["row"]))]
        for seed in SEEDS:
            h=fit["seeds"][str(seed)]
            checkpoints=h["folds"] if name=="dev" else [h["all"]]
            reports[seed][name],history[seed][name]=evaluate(data,checkpoints,folds,True)
    signed=contrasts(reports)
    return dict(status=STATUS,fit_lock=sha(fitfile),inputs=inputs,contrasts=signed,decision=decide(signed),
                history=history,panels=reports)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("payload",type=Path)
    p.add_argument("context",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    a.out.write_text(json.dumps(run(a.payload,a.context,a.work),indent=2,sort_keys=True)+"\n")

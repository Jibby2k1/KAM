#!/usr/bin/env python3
"""Measure matched acquisition on sequence skills, latent regimes, and regression."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from audit_kam_mixed_support_use import turn_off
from kam.data.markov_induction import posterior_predictive
from kam_math_kl_protocol import write_json
from kam_mixed_arithmetic_match import counts
from kam_mixed_capability_acquisition import (
    ALPHA, OPTIONS, ROOT, SOURCE, TASKS as BASE_TASKS, WIDTH, bundle_hash,
    file_hash, model, sample, extract,
)
from kam_mixed_rotary_replication import rotary
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld01-extended-acquisition-v1"
TASKS = (*BASE_TASKS, "hidden-regime", "unseen-regression")
ARMS = ("T0", "T1", "K0", "K1")
SEEDS = (959719, 959723, 959753, 959773, 959779)
STEPS, BATCH = 4096, 72
CORE_STEPS = (0, 4, 16, 64, 128, 256, 512, 1024, 2048, 3072, STEPS)
PANELS = {
    "validation": (959801, 256, (48, 80), .035, .80),
    "test": (959809, 1024, (48, 80), .035, .80),
    "shifted": (959827, 1024, (80,), .160, .68),
}
SOURCES = (*SOURCE, "scripts/kam_extended_acquisition.py",
           "scripts/kam_mixed_arithmetic_match.py", "scripts/kam_mixed_rotary_replication.py",
           "scripts/audit_kam_mixed_support_use.py", "kam/transformer/positional_controls.py")
FIRST_HIDDEN_TOKEN = 69
FIRST_REGRESSION_TOKEN = 68
SCALAR_HEAD = 69
OUTPUT_SCALE = 192.0


def function_pool():
    rng = np.random.default_rng(959861)
    result = {s: [] for s in ("fit", "validation", "test", "shifted")}
    for slope in (*range(-12, 0), *range(1, 13)):
        slopes = rng.permutation(np.arange(-56, 57))
        for split, subset in zip(("fit", "validation", "test"), (slopes[:69], slopes[69:91], slopes[91:]), strict=True):
            result[split].extend((slope, int(b)) for b in subset)
    result["shifted"] = list(product((*range(-17, -12), *range(13, 18)), range(-56, 57)))
    arrays = {k: np.asarray(v, dtype=np.int16) for k,v in result.items()}
    assert len(set().union(*(set(v) for v in result.values()))) == sum(map(len,arrays.values()))
    return arrays


def normalizer(pool):
    y = pool[:, :1]*(2*np.arange(8)-7)+pool[:, 1:]
    return float(np.mean(np.square(y/OUTPUT_SCALE)))


def emission_posterior(obs, hazard, confidence):
    p = np.full(len(obs), .5, dtype=float)
    for column in obs.T:
        predictive = (1-hazard)*p+hazard*(1-p)
        like = np.where(column==1, confidence, 1-confidence)
        p = predictive*like/(predictive*like+(1-predictive)*(1-like))
    return np.stack((1-p, p), axis=-1)


def hidden(n, width, hazard, confidence, rng):
    flips = rng.random((n,width-2)) < hazard
    flips[:, 0] = rng.integers(2, size=n).astype(bool)
    states = (np.cumsum(flips, axis=1) % 2).astype(np.uint8)
    emissions = np.bitwise_xor(states, rng.random(states.shape) >= confidence)
    tokens = np.full((n,width), FIRST_HIDDEN_TOKEN, dtype=np.uint8)
    tokens[:, 1:-1] = emissions
    return tokens, states[:, -1].astype(np.float32)


def regression(n, width, pool, rng):
    use = pool[rng.integers(len(pool), size=n)].astype(np.int64)
    target_x = rng.integers(8, size=n)
    demo_x = rng.random((n,7)).argsort(axis=-1)
    demo_x += demo_x >= target_x[:,None]
    raw_y = use[:,:1]*(2*demo_x-7)+use[:,1:]
    target_y = use[:,0]*(2*target_x-7)+use[:,1]
    encoded = raw_y+256
    assert encoded.min()>=0 and encoded.max()<512
    triples = np.stack((demo_x, 8+encoded//64, 8+encoded//8%8, 8+encoded%8),axis=-1)
    start = rng.integers(1,width-28,size=n)
    tokens = rng.integers(56,64,(n,width),dtype=np.uint8)
    tokens[:, 0] = FIRST_REGRESSION_TOKEN
    tokens[:, -1] = target_x
    tokens[np.arange(n)[:,None],start[:,None]+np.arange(28)] = triples.reshape(n,28).astype(np.uint8)
    return tokens, (target_y/OUTPUT_SCALE).astype(np.float32)


def regression_oracle(rows):
    predictions = []
    for row in rows:
        raw = row[1:-1][row[1:-1]<16].astype(np.int64).reshape(7,4)
        x = raw[:,0]
        y = (raw[:,1:]-8)@np.array([64,8,1])-256
        assert len(set(x))==7 and row[-1] not in x
        slope, remainder = divmod(int(y[1]-y[0]), int(x[1]-x[0]))
        assert remainder==0 and np.array_equal(y, y[0]+slope*(x-x[0]))
        predictions.append((y[0]+slope*(int(row[-1])-x[0]))/OUTPUT_SCALE)
    return np.asarray(predictions, dtype=np.float32)


def generate(seed, split, n, width, pools):
    h,c = (.035,.80) if split=="fit" else PANELS[split][-2:]
    streams = [np.random.default_rng(np.random.SeedSequence([959911,seed,width,i])) for i in range(len(TASKS))]
    return [*[sample(i,n,width,streams[i]) for i in range(len(BASE_TASKS))],
            hidden(n,width,h,c,streams[-2]), regression(n,width,pools[split],streams[-1])]


def fingerprints(raw):
    return {name: bundle_hash(*pair) for name,pair in zip(TASKS,raw,strict=True)}


def check_generators(pools):
    assert len(pools["fit"])==1656 and normalizer(pools["fit"]) > 0
    outcomes = generate(959941, "test", 48, WIDTH, pools)
    for j,(x,y) in enumerate(outcomes[1:4],start=1):
        assert [extract(row,j) for row in x]==y.tolist()
    np.testing.assert_array_equal(regression_oracle(outcomes[-1][0]), outcomes[-1][1])
    for n in (1,2,3,4):
        options = np.asarray(list(product((0,1), repeat=n)))
        analytic = emission_posterior(options, .035, .80)[:, 1]
        direct = []
        for x in options:
            p = .5 * np.prod(np.where(options[:,1:]==options[:,:-1],.965,.035),axis=1)
            p *= np.prod(np.where(options==x,.80,.20),axis=1)
            direct.append(p[options[:,-1]==1].sum()/p.sum())
        np.testing.assert_allclose(analytic,direct,rtol=0,atol=1e-14)


def protocol(work):
    pools = function_pool()
    check_generators(pools)
    frozen = {q: {str(w): fingerprints(generate(seed,q,n,w,pools)) for w in widths}
              for q,(seed,n,widths,_,_) in PANELS.items()}
    arithmetic = {a: {str(c): counts(model(SEEDS[0],a,"cpu"),WIDTH,BATCH,c)["estimated_train_flops"]
                      for c in (True,False)} for a in ARMS}
    budget_step = round(arithmetic["K1"]["True"]*STEPS/arithmetic["T1"]["True"])
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json", {
        "protocol":PROTOCOL, "sources":{x:file_hash(ROOT/x) for x in SOURCES},
        "arms":ARMS,"seed_pairs":SEEDS,"tasks":TASKS,"steps":STEPS,"batch":BATCH,
        "steps_measured":sorted({*CORE_STEPS,budget_step}),"estimated_matched_T1_update":budget_step,
        "anchor_K1_update":STEPS,"estimated_train_flops_per_step":arithmetic,
        "matmul_compute_scope":"separate estimates for triangular causal and all attention pairs, with optimizer and routing checks excluded",
        "heldout_panels":frozen,"regression_function_pool_sha256":{k:bundle_hash(v,v[:0]) for k,v in pools.items()},
        "regression_normalizer":normalizer(pools["fit"]),"regression_split":"unseen slope/intercept pairs, with disjoint out-of-range slopes in shifted",
        "metrics":{"classification":"sampled cross entropy and accuracy", "hidden":"excess CE against exact prefix posterior",
                   "regression":"MSE divided by fit population second moment"},
        "retention_count":3,"accuracy_thresholds":[.4,.6,.8],"hidden_accuracy_thresholds":[.6,.75,.9],
        "regression_nmse_thresholds":[.75,.5,.25],"position":"rotary in all arms",
        "primary":{"arm":"K1-T1","width":80,"panel":"test", "min_favorable_fit_seeds":4,
                   "max_hidden_excess_ce_difference":-.01,"max_regression_nmse_difference":-.03,
                   "decision":"both margins at equal exposure, with paired seed-and-episode upper bounds below zero"},
    })


def evaluation_panels(part, pools, lock, device):
    seed,n,widths,h,c = PANELS[part]
    result = {}
    for w in widths:
        raw = generate(seed,part,n,w,pools)
        assert fingerprints(raw)==lock["heldout_panels"][part][str(w)]
        trans = raw[0][0][:,1:].astype(np.int64)
        previous = trans[:,:-1]
        last = trans[:,-1:]
        counts_seen = np.eye(OPTIONS)[trans].sum(axis=1)
        prev_out = np.eye(OPTIONS)[trans[:,1:]]*(previous==last)[...,None]
        transition_refs = {
            "uniform": np.full((n,OPTIONS),1./OPTIONS),
            "unigram": (counts_seen+ALPHA)/(counts_seen.sum(1,keepdims=True)+OPTIONS*ALPHA),
            "bigram": (prev_out.sum(1)+1)/(prev_out.sum((1,2))[:,None]+OPTIONS),
            "oracle": posterior_predictive(trans,np.full((OPTIONS,OPTIONS),ALPHA))[:,-1],
        }
        hidden_ref = emission_posterior(raw[-2][0][:,1:-1],h,c)
        np.testing.assert_array_equal(regression_oracle(raw[-1][0]), raw[-1][1])
        result[w] = ([(torch.as_tensor(x,device=device,dtype=torch.long),y) for x,y in raw], transition_refs, hidden_ref)
    return result


@torch.inference_mode()
def score(net, panels, variance, per_episode=False):
    result = {}
    for width,(panel,transition,hidden_ref) in panels.items():
        rows = {}
        for i,(name,(x,y)) in enumerate(zip(TASKS,panel,strict=True)):
            logits = torch.cat([net(b)[:,-1] for b in x.split(64)]).float()
            if name=="unseen-regression":
                predicted = logits[:,SCALAR_HEAD].cpu().numpy().astype(float)
                loss = np.square(predicted-y)
                metrics = {"mse":loss,"nmse":loss/variance,"zero_nmse":np.square(y)/variance}
            else:
                p = logits[:,:2 if name=="hidden-regime" else OPTIONS].double().log_softmax(-1).cpu().numpy()
                guess = p.argmax(axis=-1)
                y = y.astype(np.int64)
                metrics = {"nll":-p[np.arange(len(y)),y], "accuracy":guess==y}
                if i==0:
                    ref = transition["oracle"]
                    metrics["excess_ce"] = (ref*(np.log(ref)-p)).sum(1)
                    for tag,prior in transition.items():
                        metrics[tag+"_nll"] = -np.log(prior[np.arange(len(y)),y])
                if name=="hidden-regime":
                    metrics["excess_ce"] = (hidden_ref*(np.log(hidden_ref)-p)).sum(1)
                    metrics["oracle_accuracy"] = hidden_ref.argmax(axis=-1)==y
                    metrics["brier"] = np.square(np.exp(p[:,1])-y)
            stats = {k:float(np.mean(v)) for k,v in metrics.items()}
            if per_episode:
                stats["examples"] = {k:v.tolist() for k,v in metrics.items()}
            rows[name] = stats
        result[str(width)] = rows
    return result


def fit(work, arm, seed, smoke=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cpu" if smoke else "cuda")
    manifest = work/"manifest.json"
    lock = read(manifest)
    assert lock["protocol"]==PROTOCOL and all(file_hash(ROOT/p)==h for p,h in lock["sources"].items())
    pools = function_pool()
    assert {k:bundle_hash(v,v[:0]) for k,v in pools.items()}==lock["regression_function_pool_sha256"]
    steps = 8 if smoke else STEPS
    per_task = BATCH//len(TASKS)
    raw = generate(seed,"fit",steps*per_task,WIDTH,pools)
    x,y = (torch.as_tensor(np.stack([
        p[i].reshape(steps,per_task,*p[i].shape[1:]) for p in raw],axis=1),
        device=device,dtype=(torch.long if i==0 else torch.float32)) for i in (0,1))
    panels = {q:evaluation_panels(q,pools,lock,device) for q in PANELS}
    net = model(seed,arm,device)
    rotary(net,device)
    optim = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001,weight_decay=.01,fused=not smoke)
    variance = lock["regression_normalizer"]
    trace,matched = {},None
    elapsed, measure_time = 0.,0.
    if not smoke:
        torch.cuda.reset_peak_memory_stats()
    last = perf_counter()
    for step in range(steps+1):
        if step in lock["steps_measured"] or step==steps:
            if not smoke:
                torch.cuda.synchronize()
            elapsed += perf_counter()-last
            begin = perf_counter()
            trace[str(step)] = {
                "validation":score(net,panels["validation"],variance),
                "training_seconds":elapsed,"labels":step*BATCH,
                "gate_values":[float(layer.gate.logit.detach()) for layer in net.memory_layers],
            }
            if not smoke and arm=="T1" and step==lock["estimated_matched_T1_update"]:
                matched = score(net,panels["test"],variance,True)
            measure_time += perf_counter()-begin
            last = perf_counter()
        if step==steps:
            break
        optim.zero_grad(set_to_none=True)
        logits = net(x[step].reshape(BATCH,WIDTH))[:,-1,:].reshape(len(TASKS),per_task,-1)
        target = y[step]
        base = cross_entropy(logits[:4,:,:OPTIONS].reshape(-1,OPTIONS),target[:4].long().reshape(-1))
        regime = cross_entropy(logits[-2,:,:2],target[-2].long())
        error = (logits[-1,:,SCALAR_HEAD]-target[-1]).square().mean()/variance
        ((4*base+regime+error)/6).backward()
        optim.step()
    final = {q:score(net,panels[q],variance,True) for q in ("test","shifted")}
    clamped = None
    if net.memory_layers:
        with turn_off(net):
            clamped = score(net,panels["test"],variance,True)
    tag = f"{'smoke-' if smoke else ''}ld-extended-{arm}-{seed}"
    if not smoke:
        checkpoint = work/f"{tag}.pt"
        temporary = checkpoint.with_suffix(".pending")
        torch.save({"model":net.state_dict(),"optimizer":optim.state_dict(),"manifest_sha256":file_hash(manifest)},temporary)
        temporary.replace(checkpoint)
    write_json(work/f"{tag}.json", {
        "protocol":PROTOCOL,"manifest_sha256":file_hash(manifest),"seed":seed,"arm":arm,"steps":steps,
        "training_sha256":fingerprints(raw),"trace":trace,"test":final,
        "test_at_matched_arithmetic":matched,"test_bank_clamped":clamped,"diagnostic_seconds":measure_time,
        "parameters":sum(p.numel() for p in net.parameters()),
        "peak_gpu_bytes":torch.cuda.max_memory_allocated() if not smoke else 0,
        "gpu":torch.cuda.get_device_name() if not smoke else None,
        "checkpoint_sha256":file_hash(work/f"{tag}.pt") if not smoke else None,
    })


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","fit","smoke"))
    p.add_argument("work",type=Path)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.phase=="freeze":
        protocol(a.work)
    else:
        fit(a.work,a.arm,a.seed,a.phase=="smoke")

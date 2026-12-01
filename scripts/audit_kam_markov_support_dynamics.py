#!/usr/bin/env python3
"""Trace held-out activations and intervene on learned Markov support reads."""

import argparse
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import numpy as np
import torch

from kam.data.markov_induction import episodes, posterior_predictive
from kam_learning_dynamics_markov import ARMS, EVAL_SEED, SEEDS, STATES, WIDTH, construct, hash_file, route_capture
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL = "kam-ld02-ld06-markov-support-dynamics-v1"
AGES = (0,4,16,64,256,1024)
PROBE_SEED = 570962
TEST_EPISODES = 512
DEV_EPISODES = 256
SITES = (7,15,31,63)
MEMORY_POLICIES = ("gate-layer0-off","gate-layer1-off","all-gates-off","permute-values","mean-value")
SHIFT = 13


def entropy(values):
    p = values[values > 0] / values.sum()
    return float(-(p*np.log(p)).sum())


def spectrum(x):
    centered = x - x.mean(axis=0,keepdims=True)
    cov = centered.T @ centered / (len(x) - 1)
    eig = np.linalg.eigvalsh(cov).clip(min=0)
    total = float(eig.sum())
    if total == 0:
        return {"trace":0.0,"effective_rank":0.0,"participation_ratio":0.0,"leading_share":0.0}
    return {"trace":total,"effective_rank":float(np.exp(entropy(eig))),
            "participation_ratio":float(total**2/np.square(eig).sum()),"leading_share":float(eig[-1]/total)}


def cka(a,b):
    x,y = (z - z.mean(axis=0,keepdims=True) for z in (a,b))
    divisor = np.linalg.norm(x.T@x) * np.linalg.norm(y.T@y)
    return float(np.square(x.T@y).sum()/divisor) if divisor else None


def conditional_information(address, current, outcome, supports):
    score = 0.
    for token in range(STATES):
        take = current == token
        if np.count_nonzero(take) == 0:
            continue
        counts = np.bincount(address[take]*STATES+outcome[take],minlength=supports*STATES)
        joint = counts.reshape(supports,STATES)
        score += take.mean() * (entropy(joint.sum(axis=0)) + entropy(joint.sum(axis=1)) - entropy(joint.ravel()))
    return float(score / np.log(2))


def panels():
    def make(split, n, stage):
        raw = episodes(split=split,seed=PROBE_SEED,batch=stage,rows=n,states=STATES,width=WIDTH,concentration=.5)
        visible = raw.symbols[:,:-1]
        return raw,visible,posterior_predictive(visible,np.full((STATES,STATES),.5))
    return make("validation",DEV_EPISODES,1),make("test",TEST_EPISODES,2)


def freeze(work, previous):
    assert PROBE_SEED != EVAL_SEED and PROBE_SEED not in SEEDS
    dev,test=panels()
    parent=previous/"ld-markov-manifest.json"
    smoke=previous/"ld-markov-smoke.json"
    excluded=set(read(parent)["evaluation"]["validation_matrix_sha256"])
    training_source = {p.stem: hash_file(p) for p in (parent,smoke)}
    assert read(smoke)["passed"]
    train = {}
    for seed,arm in product(SEEDS,ARMS):
        path=previous/f"ld-markov-{seed}-{arm}.json"
        outcome=read(path)
        assert outcome["manifest_sha256"] == hash_file(parent)
        excluded.update(x for q in outcome["test"].values() for x in q["matrix_sha256"])
        train[f"{seed}-{arm}"] = {"receipt_sha256":hash_file(path),
                                 "checkpoints":{str(x["step"]):x["snapshot_sha256"] for x in outcome["validation"]
                                                if x["step"] in AGES}}
    assert len(excluded) == 512
    hashes = [list(dev[0].matrix_ids()),list(test[0].matrix_ids())]
    assert len(set(hashes[0]+hashes[1]+list(excluded))) == DEV_EPISODES+TEST_EPISODES+512
    write_json(work/"ld-support-manifest.json",{"protocol":PROTOCOL,"source_sha256":hash_file(Path(__file__)),
               "parent_sha256":training_source,"fit_locks":train,"matrix_ids":hashes,"ages":AGES,"positions":SITES,
               "probe_seed":PROBE_SEED,"roll":SHIFT})


@contextmanager
def capture_features(model):
    stored={}
    handles=[]
    for i,block in enumerate(model.blocks):
        def block_forward(_module,_args,out,index=i):
            stored[f"{index}/before"] = out[:,SITES].detach()
        handles.append(block.register_forward_hook(block_forward))
    for i,layer in enumerate(model.memory_layers):
        def memory_forward(_module,_args,out,index=i):
            stored[f"{index}/after"] = stored[f"{index}/before"] + out[:,SITES]
        handles.append(layer.register_forward_hook(memory_forward))
    try:
        yield stored
    finally:
        for hook in handles:
            hook.remove()


@contextmanager
def intervention(model, name, average):
    if name == "native":
        yield
        return
    if name == "attention-off":
        forward = [b.attn.forward for b in model.blocks]
        def suppress(query,*args,**kwargs):
            del args,kwargs
            return torch.zeros_like(query),None
        try:
            for block in model.blocks:
                block.attn.forward = suppress
            yield
        finally:
            for block,original in zip(model.blocks,forward,strict=True):
                block.attn.forward=original
        return
    assert name in MEMORY_POLICIES and len(model.memory_layers) == 2
    backup = [(m.gate.logit.clone(),m.experts.values.clone()) for m in model.memory_layers]
    try:
        for i,layer in enumerate(model.memory_layers):
            if name in (f"gate-layer{i}-off","all-gates-off"):
                layer.gate.logit.zero_()
            if name == "permute-values":
                layer.experts.values.copy_(backup[i][1].roll(SHIFT,dims=0))
            if name == "mean-value":
                layer.experts.values.copy_(average[i].expand_as(layer.experts.values))
        yield
    finally:
        for layer,(gate,values) in zip(model.memory_layers,backup,strict=True):
            layer.gate.logit.copy_(gate)
            layer.experts.values.copy_(values)


def log_gap(logits,oracle):
    scores = logits[:,-1].log_softmax(-1).double().cpu().numpy()
    return (oracle*(np.log(oracle)-scores)).sum(axis=1)


def evaluate(work,previous,seed):
    path=work/"ld-support-manifest.json"
    spec=read(path)
    assert spec["protocol"] == PROTOCOL and spec["source_sha256"] == hash_file(Path(__file__))
    for name,digest in spec["parent_sha256"].items():
        assert hash_file(previous/f"{name}.json") == digest
    ready=read(previous/"ld-markov-smoke.json")
    gpu=torch.cuda.get_device_name()
    assert gpu == ready["gpu"] and str(torch.__version__) == ready["torch"]
    test_rng=np.random.default_rng(PROBE_SEED+seed)
    dev,test=panels()
    assert [list(dev[0].matrix_ids()),list(test[0].matrix_ids())] == spec["matrix_ids"]
    x_val,x_test=(torch.as_tensor(panel[1],device="cuda") for panel in (dev,test))
    p=test[2][:,-1]
    current=test[1][:,-1]
    oracle_state=p.argmax(axis=-1)
    untied=(p==p.max(axis=-1,keepdims=True)).sum(axis=-1)==1
    rows={}
    with torch.inference_mode():
        for arm in ARMS:
            label=f"{seed}-{arm}"
            lock=spec["fit_locks"][label]
            assert lock["receipt_sha256"] == hash_file(previous/f"ld-markov-{label}.json")
            model=construct(seed,arm,torch.device("cuda")).eval()
            initial={}
            records=[]
            for age in AGES:
                artifact=previous/"snapshots"/label/f"{age}.pt"
                assert hash_file(artifact) == lock["checkpoints"][str(age)]
                model.load_state_dict(torch.load(artifact,map_location="cpu",weights_only=True)["model"])
                with capture_features(model) as hidden, route_capture(model) as routed:
                    logits=model(x_test)
                    native=log_gap(logits,p)
                synth={}
                for name,features in hidden.items():
                    for j,position in enumerate(SITES):
                        matrix=features[:,j].double().cpu().numpy()
                        site=f"{name}@{position+1}"
                        initial.setdefault(site,matrix)
                        synth[site]={**spectrum(matrix),"linear_cka_to_initial":cka(initial[site],matrix)}
                if routed:
                    with route_capture(model) as fitted:
                        model(x_val)
                    averages = []
                    for i,(idx,w) in enumerate(fitted):
                        module=model.memory_layers[i]
                        value=module.experts.values[idx]
                        averages.append((value*w[:,:,None]).sum(dim=1).mean(dim=0))
                else:
                    averages=[]
                addresses=[]
                for idx,weights in routed:
                    top=idx.reshape(TEST_EPISODES,WIDTH,-1)[:,-1,0].cpu().numpy()
                    subsets=(top[untied],current[untied],oracle_state[untied])
                    k=weights.shape[-1]
                    supports=model.memory_layers[len(addresses)].keys.shape[0]
                    observed=conditional_information(*subsets,supports)
                    permuted=[]
                    for _ in range(100):
                        sham=subsets[2].copy()
                        for state in range(STATES):
                            locations=np.flatnonzero(subsets[1]==state)
                            sham[locations]=test_rng.permutation(sham[locations])
                        permuted.append(conditional_information(subsets[0],subsets[1],sham,supports))
                    addresses.append({"count":int(np.count_nonzero(untied)),"top_k":k,"conditional_information_bits":observed,
                                      "fixed_state_shuffle_median_bits":float(np.median(permuted)),
                                      "fixed_state_shuffle95_bits":float(np.quantile(permuted,.95))})
                outcomes={"native":native.tolist()}
                for mode in (("attention-off",*MEMORY_POLICIES) if averages else ("attention-off",)):
                    with intervention(model,mode,averages):
                        alternate=log_gap(model(x_test),p)
                        outcomes[mode]=alternate.tolist()
                assert np.isfinite(list(outcomes.values())).all()
                if age==0 and averages:
                    assert all(outcomes[mode] == outcomes["native"] for mode in MEMORY_POLICIES)
                records.append({"step":age,"features":synth,"route_dependence":addresses,"predictive_oracle_kl":outcomes})
            rows[arm]=records
    write_json(work/f"ld-support-{seed}.json",{"protocol":PROTOCOL,"seed":seed,"manifest_sha256":hash_file(path),
               "gpu":gpu,"torch":str(torch.__version__),"rows":rows})


def summary(work,output):
    path=work/"ld-support-manifest.json"
    spec=read(path)
    assert spec["source_sha256"] == hash_file(Path(__file__))
    packets=[]
    signed={path.stem:hash_file(path)}
    for seed in SEEDS:
        q=work/f"ld-support-{seed}.json"
        doc=read(q)
        assert doc["seed"] == seed and doc["manifest_sha256"] == hash_file(path)
        assert all(tuple(row["step"] for row in doc["rows"][arm]) == AGES for arm in ARMS)
        packets.append(doc["rows"])
        signed[q.stem]=hash_file(q)
    draws=np.random.default_rng(PROBE_SEED).integers(TEST_EPISODES,size=(10000,TEST_EPISODES))
    result={}
    for arm in ARMS:
        profiles={}
        for i,age in enumerate(AGES):
            groups=[p[arm][i] for p in packets]
            variants=[row["predictive_oracle_kl"] for row in groups]
            native=np.stack([one["native"] for one in variants])
            shifts={}
            for mode in variants[0]:
                y=np.stack([one[mode] for one in variants])
                diff=y-native
                by_episode=diff.mean(axis=0)
                shifts[mode]={"absolute_oracle_kl":float(y.mean()),
                              "difference_nats":float(diff.mean()),"by_seed":diff.mean(axis=1).tolist(),
                              "paired_episode95":np.quantile(by_episode[draws].mean(axis=1),(.025,.975)).tolist()}
            profiles[str(age)]={"shifts":shifts,"features":[r["features"] for r in groups],
                                "route_dependence":[r["route_dependence"] for r in groups]}
        result[arm]=profiles
    main=result["K1"][str(AGES[-1])]["shifts"]["all-gates-off"]
    gate=main["difference_nats"]>=.01 and main["paired_episode95"][0]>0 and sum(x>0 for x in main["by_seed"])>=2
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":signed,"frozen_cases":TEST_EPISODES,"primary_gate":gate,
                       "observations":result})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","evaluate","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    args=p.parse_args()
    np.seterr(divide="raise",invalid="raise",over="raise")
    if args.phase=="freeze":
        freeze(args.work,args.target)
    elif args.phase=="evaluate":
        assert args.seed in SEEDS
        torch.set_float32_matmul_precision("highest")
        evaluate(args.work,args.target,args.seed)
    else:
        summary(args.work,args.target)

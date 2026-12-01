#!/usr/bin/env python3
"""Select an inference-visible rotary position policy on independent development prompts."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from audit_kam_rotary_placement_sweep import ARMS, SEEDS, attest_fit, check_parent
from kam.transformer.positional_controls import angles
from kam_math_kl_protocol import write_json
from kam_mixed_capability_acquisition import OPTIONS, ROOT, bundle_hash, file_hash, model
from kam_mixed_rotary_replication import SOURCES as PARENT_SOURCES, rotary
from prepare_kam_qasper_sufficiency import read
from summarize_kam_mixed_rotary_replication import paired_intervals

PROTOCOL = "kam-ld04-rotary-position-policy-v1"
PHASES = {"development": (972173, 128), "test": (972191, 512)}
WIDTHS = (48, 80, 112, 160)
RANGES = {48:(1,12,21), 80:(3,27,53), 112:(3,43,85), 160:(3,67,133)}
CASES = ("near", "middle", "far")
POLICIES = {"native": ((), None, 1.0)}
for layers, layer_name in (((1,),"last"),((0,1),"both")):
    for kind, factor_set in (("linear",(.375,.5,.625,.75,.875)),("protect-tail",(.375,.625,.875))):
        for factor in factor_set:
            POLICIES[f"{layer_name}-{kind}-{factor}"] = (layers,kind,factor)
SOURCES = (*PARENT_SOURCES, "scripts/eval_kam_rotary_position_policy.py",
           "scripts/audit_kam_rotary_placement_sweep.py","scripts/summarize_kam_mixed_rotary_replication.py")


def material(split):
    seed,n = PHASES[split]
    panel = {}
    for width in WIDTHS:
        rng = np.random.default_rng(np.random.SeedSequence([seed,width]))
        keys = rng.random((n,16)).argsort(axis=1)[:,:12]+24
        values = rng.integers(OPTIONS,size=keys.shape)
        target = rng.integers(12,size=n)
        gold = values[np.arange(n),target]
        swapped = (gold+rng.integers(1,OPTIONS,size=n))%OPTIONS
        labels = np.stack((gold,swapped)).astype(np.uint8)
        filler = rng.integers(56,64,size=(n,width-26),dtype=np.uint8)
        block = np.stack((keys,values),axis=-1).reshape(n,-1)
        marker = np.full((n,1),66)
        query = keys[np.arange(n),target,None]
        variants = {}
        for place,start in zip(CASES,reversed(RANGES[width]),strict=True):
            parts = (marker,filler[:,:start-1],block,filler[:,start-1:],query)
            a = np.concatenate(parts,axis=1).astype(np.uint8)
            b = a.copy()
            at = start+2*target+1
            b[np.arange(n),at]=swapped
            assert a.shape==(n,width) and ((a!=b).sum(axis=1)==1).all()
            assert np.array_equal(a[np.arange(n),at-1],a[:,-1])
            assert np.array_equal(a[np.arange(n),at],labels[0])
            variants[place] = (np.stack((a,b)),labels)
        panel[width]=variants
    return panel


def pins(panel):
    return {str(w):{p:bundle_hash(*v) for p,v in r.items()} for w,r in panel.items()}


def freeze(work,parent):
    sig = check_parent(parent)
    attest = {f"{a}-{s}":attest_fit(parent,sig,a,s) for a in ARMS for s in SEEDS}
    all_panels = {k:pins(material(k)) for k in PHASES}
    assert not set.intersection(*({h for p in table.values() for h in p.values()} for table in all_panels.values()))
    work.mkdir(parents=True,exist_ok=True)
    write_json(work/"manifest.json",{
        "protocol":PROTOCOL,"parent_manifest_sha256":sig,"checkpoints":attest,
        "panels":all_panels,"policies":POLICIES,"positions":RANGES,"arms":ARMS,"fit_seeds":SEEDS,
        "sources":{p:file_hash(ROOT/p) for p in SOURCES},
        "selection":"one shared policy maximizing mean 160-token middle recovery on development, with each arm's near placement no more than two points below native at each width",
        "tie_break":"prefer native, then protocol insertion order",
        "acceptance":"160-token middle paired recovery +10 points in both arms, paired interval above zero and at least 4/5 favorable fit seeds, joint near noninferiority bound at least -2 points for each arm and width",
    })


def spec(work,parent):
    path = work/"manifest.json"
    lock = read(path)
    assert lock["protocol"]==PROTOCOL and lock["parent_manifest_sha256"]==check_parent(parent)
    assert all(file_hash(ROOT/f)==h for f,h in lock["sources"].items())
    return path,lock


@contextmanager
def position_table(net,width,policy):
    ids,kind,factor = POLICIES[policy]
    backup = []
    try:
        for i in ids if width>48 else ():
            attention = net.blocks[i].attn
            backup.append((attention,attention.sin,attention.cos))
            last = attention.minimum+len(attention.sin)
            rows = torch.arange(attention.minimum,last,dtype=torch.float32)
            if kind=="linear":
                mapped = rows*factor
            else:
                knee = width-1-24
                mapped = torch.where(rows<knee,knee+factor*(rows-knee),rows)
            freq = angles(attention.width,1,2)[0]
            phase = (mapped[:,None]*freq[None,:]).to(attention.sin.device)
            attention.sin,attention.cos = phase.sin(),phase.cos()
        yield
    finally:
        for attention,sin,cos in backup:
            attention.sin,attention.cos = sin,cos


@torch.inference_mode()
def evaluate(net,panel,policy,device,per_episode):
    result = {}
    for width,variants in panel.items():
        with position_table(net,width,policy):
            for place,(rows,gold) in variants.items():
                tokens = torch.as_tensor(rows.reshape(-1,width),dtype=torch.long,device=device)
                logits = torch.cat([net(x)[:,-1,:OPTIONS] for x in tokens.split(64)]).double().log_softmax(-1)
                p = logits.cpu().numpy().reshape(2,len(gold[0]),OPTIONS)
                joint = (p.argmax(-1)==gold).all(0)
                loss = -np.take_along_axis(p,gold[...,None],axis=-1).squeeze(-1).mean(0)
                result.setdefault(str(width),{})[place] = {
                    "joint_exact":float(joint.mean()),"nll":float(loss.mean()),
                    **({"joint":joint.tolist(),"per_pair_nll":loss.tolist()} if per_episode else {}),
                }
    return result


def fit_cell(work,parent,split,arm,seed,device):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    manifest,lock = spec(work,parent)
    key = f"{arm}-{seed}"
    assert attest_fit(parent,lock["parent_manifest_sha256"],arm,seed)==lock["checkpoints"][key]
    model_path = parent/f"ld-rotary-{key}.pt"
    net = model(seed,arm,device)
    rotary(net,device)
    net.load_state_dict(torch.load(model_path,map_location="cpu",weights_only=True)["model"])
    panel = material(split)
    assert pins(panel)==lock["panels"][split]
    if split=="development":
        candidates = tuple(POLICIES)
        selection = None
    else:
        path = work/"selection.json"
        selection = file_hash(path)
        picked = read(path)
        assert picked["protocol"]==PROTOCOL and picked["manifest_sha256"]==file_hash(manifest)
        candidates = tuple(dict.fromkeys(("native",picked["selected"])))
    outputs = {p:evaluate(net,panel,p,device,split=="test") for p in candidates}
    write_json(work/f"ld-rotary-policy-{split}-{key}.json",{
        "protocol":PROTOCOL,"manifest_sha256":file_hash(manifest),"fit_identity":lock["checkpoints"][key],
        "split":split,"seed":seed,"arm":arm,"selection_sha256":selection,"outcomes":outputs,"device":device,
    })


def load_rows(work,manifest,part):
    data,signatures = {},{}
    for a in ARMS:
        for s in SEEDS:
            path = work/f"ld-rotary-policy-{part}-{a}-{s}.json"
            row = read(path)
            assert (row["protocol"],row["manifest_sha256"],row["arm"],row["seed"],row["split"])==(PROTOCOL,manifest,a,s,part)
            data[a,s]=row
            signatures[path.stem]=file_hash(path)
    return data,signatures


def choose(work,parent):
    manifest,_ = spec(work,parent)
    sig = file_hash(manifest)
    rows, receipts = load_rows(work,sig,"development")

    def mean(a,p,w,d):
        return float(np.mean([rows[a,s]["outcomes"][p][str(w)][d]["joint_exact"] for s in SEEDS]))

    valid, scores = {},{}
    for policy in POLICIES:
        margin = {(a,w): mean(a,policy,w,"near")-mean(a,"native",w,"near") for a in ARMS for w in WIDTHS}
        valid[policy] = min(margin.values())>=-.02
        scores[policy] = {"eligible":valid[policy],"middle_mean":float(np.mean([mean(a,policy,160,"middle") for a in ARMS])),
                          "near_change":{f"{a}-{w}":v for (a,w),v in margin.items()}}
    selected = max((p for p in POLICIES if valid[p]),key=lambda p:scores[p]["middle_mean"])
    write_json(work/"selection.json",{
        "protocol":PROTOCOL,"manifest_sha256":sig,"selected":selected,"development_sha256":receipts,
        "candidates":scores,
    })


def summarize(work,parent,output):
    manifest,_ = spec(work,parent)
    sig = file_hash(manifest)
    selection = work/"selection.json"
    picked = read(selection)
    policy = picked["selected"]
    rows, receipts = load_rows(work,sig,"test")
    _,dev_receipts = load_rows(work,sig,"development")
    assert picked["development_sha256"]==dev_receipts
    assert all(r["selection_sha256"]==file_hash(selection) for r in rows.values())
    contrast={}
    for a in ARMS:
        for w in WIDTHS:
            for place in CASES:
                how = lambda p: np.asarray([rows[a,s]["outcomes"][p][str(w)][place]["joint"] for s in SEEDS],dtype=float)
                now,before = how(policy),how("native")
                d = paired_intervals(now-before,972227)
                near = d["paired_seed_and_episode_interval"][0]>=-.02
                rescue = (d["delta"]>=.10 and d["paired_seed_and_episode_interval"][0]>0
                          and sum(v>0 for v in d["per_seed"])>=4)
                contrast.setdefault(a,{}).setdefault(str(w),{})[place] = {
                    "native":float(before.mean()),"selected":float(now.mean()),"paired":d,
                    "noninferiority_gate":near,"rescue_gate":rescue,
                }
    gate = all(contrast[a]["160"]["middle"]["rescue_gate"] and
               all(contrast[a][str(w)]["near"]["noninferiority_gate"] for w in WIDTHS) for a in ARMS)
    write_json(output,{"protocol":PROTOCOL+"-summary","manifest_sha256":sig,"raw_sha256":{**receipts,**dev_receipts},
                       "selection_sha256":file_hash(selection),"selected_policy":policy,"passed":gate,"test":contrast})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","development","choose","test","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("parent",type=Path)
    p.add_argument("--arm",choices=ARMS)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--output",type=Path)
    a = p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.parent)
    elif a.phase=="choose":
        choose(a.work,a.parent)
    elif a.phase=="summary":
        summarize(a.work,a.parent,a.output)
    else:
        fit_cell(a.work,a.parent,a.phase,a.arm,a.seed,a.device)

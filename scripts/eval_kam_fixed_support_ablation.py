#!/usr/bin/env python3
"""Separate learned support assignments from weighting inside the selected slots."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from math import exp
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_wikitext_full import DEVICE, read_adapter
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-fixed-adapter-support-ablation-v1"
WIDTH = 4096
TARGETS = 1024
MODES = ("native","uniform","derangement","common","disabled")
DOMAINS = ("wikitext","govreport")
STRIDE = 256


def frozen_rows(wiki,gov):
    wpath = wiki/"wikitext-manifest.json"
    gpath = gov/"govreport-ppl-manifest.json"
    warp,gdoc = read(wpath),read(gpath)
    assert warp["tokenizer_sha256"]==gdoc["tokenizer_sha256"] and warp["model"]==gdoc["model"]
    for seed in SEEDS:
        assert warp["checkpoint_lock"][f"{seed}-kam"]==gdoc["checkpoint_lock"][f"{seed}-kam"]
    text = wiki/"wikitext-tokens.json"
    reports = gov/"govreport-tokens.u32"
    assert digest(text)==warp["input_sha256"] and digest(reports)==gdoc["inputs_sha256"]
    payload=read(text)
    wseq=np.asarray(payload["tokens"],dtype="<u4")
    sizes=np.bincount(payload["articles"])
    assert len(sizes)==len(warp["article_heading_sha256"])==62
    starts=np.r_[0,np.cumsum(sizes[:-1])]
    gseq=np.fromfile(reports,dtype="<u4")
    eligible={i for i,q in enumerate(gdoc["reports"]) if q["tokens"]>WIDTH}
    material={name:[] for name in DOMAINS}
    for i in sorted(range(len(sizes)),key=lambda i:(-sizes[i],i)):
        n=int(sizes[i])
        if n<=WIDTH:
            continue
        key=stable(PROTOCOL+str(i)+warp["article_heading_sha256"][i])
        candidate=min(eligible,key=lambda j:(abs(n-gdoc["reports"][j]["tokens"]),stable(key+gdoc["reports"][j]["id"])))
        eligible.remove(candidate)
        linked=gdoc["reports"][candidate]
        selector=int(key[:8],16)
        def freeze_pos(docs,identity,start,count):
            room=count-(WIDTH+1)
            left=int(start)+selector*room//(2**32-1)
            ids=docs[left:left+WIDTH+1]
            assert len(ids)==WIDTH+1 and int(start)<=left<=left+WIDTH<int(start)+count
            return {"id":identity,"tokens":ids.tolist(),"position":left-int(start),"source_size":count}
        material["wikitext"].append(freeze_pos(wseq,f"article-{i}",starts[i],n))
        material["govreport"].append(freeze_pos(gseq,linked["id"],linked["start"],linked["tokens"]))
    assert all(len(v)==26 and len({r["id"] for r in v})==26 for v in material.values())
    return material,warp,gdoc


def freeze(work,wiki,gov):
    material,w,g=frozen_rows(wiki,gov)
    file=work/"support-ablation-inputs.json"
    write_json(file,material)
    write_json(work/"support-ablation-manifest.json",
               {"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),
                "corpora":{"wikitext":digest(wiki/"wikitext-manifest.json"),"govreport":digest(gov/"govreport-ppl-manifest.json")},
                "checks":{name:[{**{k:v for k,v in row.items() if k!="tokens"},"digest":keyed(row["tokens"])}
                                for row in material[name]] for name in DOMAINS},
                "inputs_sha256":digest(file),"width":WIDTH,"targets":TARGETS,"model":w["model"],
                "tokenizer_sha256":g["tokenizer_sha256"],"pins":{str(seed):w["checkpoint_lock"][f"{seed}-kam"] for seed in SEEDS}})


@contextmanager
def toggle(stack,mode,index,tallies):
    import torch

    installed=[]
    initial=stack.active
    stack.active=(mode!="disabled")
    try:
        for layer,module in enumerate(stack.modules):
            expert=module.experts
            n=len(expert.values)
            if mode=="native":
                def record(_module,args,idx=layer,slots=n):
                    route=args[1]
                    counts=torch.bincount(route.indices.reshape(-1),minlength=slots)
                    tally=tallies[idx]
                    tally["counts"]+=counts
                    tally["max_weight"]+=route.weights.float().amax(dim=-1).double().sum()
                    tally["rows"]+=len(route.indices)
                installed.append(expert.register_forward_pre_hook(record))
            elif mode=="uniform":
                def uniform(_module,args):
                    q,route=args
                    weights=torch.full_like(route.weights,1/route.weights.shape[-1])
                    return q,replace(route,weights=weights)
                installed.append(expert.register_forward_pre_hook(uniform))
            elif mode=="derangement":
                stride=n//3+17*index+19*layer
                assert 0<stride<n
                def reassign(_module,args,shift=stride,slots=n):
                    q,route=args
                    return q,replace(route,indices=(route.indices+shift)%slots)
                installed.append(expert.register_forward_pre_hook(reassign))
            elif mode=="common":
                center=expert.values.detach().mean(dim=0,keepdim=True)
                def collapse(_module,_args,value,mean=center):
                    return mean.expand_as(value)
                installed.append(expert.register_forward_hook(collapse))
        yield
    finally:
        for handle in installed:
            handle.remove()
        stack.active=initial


def run(work,root,live,index):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy
    from kam_adapter_preservation import load_registered_model, model_identity
    from kam_pretrained_adapters import mixed_precision

    lock=work/"support-ablation-manifest.json"
    spec=read(lock)
    material=work/"support-ablation-inputs.json"
    assert spec["protocol"]==PROTOCOL and spec["source_sha256"]==digest(Path(__file__))
    assert spec["inputs_sha256"]==digest(material)
    assert spec["model"]==list(model_identity(root)[:2]) and torch.cuda.get_device_name()==DEVICE
    assert spec["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    seed=SEEDS[index]
    model,_=load_registered_model(root)
    pin=spec["pins"][str(seed)]
    stack=read_adapter(model,root,live,seed,"kam",pin)
    assert stack.active and len(stack.modules)==4
    items=read(material)
    sequence={}
    for name in DOMAINS:
        assert [(r["id"],keyed(r["tokens"])) for r in items[name]]==[(r["id"],r["digest"]) for r in spec["checks"][name]]
        sequence[name]=torch.tensor([r["tokens"] for r in items[name]],device="cuda",dtype=torch.long)
        assert sequence[name].shape==(26,WIDTH+1)
    profiles,results={},{}
    def loss(ids):
        prefix=ids[:-1][None,:]
        expected=ids[-TARGETS:]
        hidden=model.model(input_ids=prefix,use_cache=False).last_hidden_state[0,-TARGETS:]
        return float(torch.stack([cross_entropy(model.lm_head(z).float(),y,reduction="sum").double()
                                 for z,y in zip(hidden.split(STRIDE),expected.split(STRIDE),strict=True)]).sum())
    order=MODES[index:]+MODES[:index]
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION),mixed_precision():
        before=loss(sequence[DOMAINS[0]][0])
        for name in DOMAINS:
            measurements={}
            for mode in order:
                stats=[{"counts":torch.zeros(len(s.experts.values),device="cuda",dtype=torch.long),
                        "max_weight":torch.zeros((),device="cuda",dtype=torch.float64),"rows":0} for s in stack.modules]
                with toggle(stack,mode,index,stats):
                    values=[loss(ids) for ids in sequence[name]]
                assert np.isfinite(values).all()
                measurements[mode]=values
                if mode=="native":
                    profiles[name]=[{"support_counts":q["counts"].tolist(),"row_count":q["rows"],
                                    "mean_max_weight":float(q["max_weight"])/q["rows"]} for q in stats]
            results[name]=measurements
            print(seed,name,"complete",flush=True)
        assert before==loss(sequence[DOMAINS[0]][0])==results[DOMAINS[0]]["native"][0]
    write_json(work/f"support-ablation-reader-{index}.json",
               {"protocol":PROTOCOL,"manifest_sha256":digest(lock),"source_sha256":spec["source_sha256"],
                "gpu":DEVICE,"seed":seed,"pin":pin,"replay_exact":True,"results":results,
                "profiles":profiles,"ids":{name:[r["id"] for r in items[name]] for name in DOMAINS}})


def summary(work,output):
    from eval_kam_live_policy_swap import estimate

    manifest=work/"support-ablation-manifest.json"
    spec=read(manifest)
    assert spec["source_sha256"]==digest(Path(__file__))
    raw={manifest.stem:digest(manifest)}
    numerics=[]
    for i,seed in enumerate(SEEDS):
        file=work/f"support-ablation-reader-{i}.json"
        data=read(file)
        assert (data["protocol"],data["gpu"],data["seed"],data["pin"])==(PROTOCOL,DEVICE,seed,spec["pins"][str(seed)])
        assert data["manifest_sha256"]==digest(manifest) and data["replay_exact"]
        assert data["ids"]=={name:[r["id"] for r in spec["checks"][name]] for name in DOMAINS}
        numerics.append(data)
        raw[file.stem]=digest(file)
    results={}
    for domain in DOMAINS:
        scores={mode:np.vstack([row["results"][domain][mode] for row in numerics]) for mode in MODES}
        counts=np.full(scores["native"].shape[-1],TARGETS)
        changes={mode:estimate(arr-scores["native"],counts,exp_transform=True) for mode,arr in scores.items() if mode!="native"}
        condition=changes["derangement"]
        layer_profiles=[]
        for row in numerics:
            profiles=[]
            for info in row["profiles"][domain]:
                values=np.asarray(info["support_counts"])
                assert values.sum()==4*info["row_count"]
                probs=values[values>0]/values.sum()
                profiles.append({"effective_support_count":float(exp(-np.dot(probs,np.log(probs)))),
                                 "slots_used":len(probs),"mean_max_weight":info["mean_max_weight"]})
            layer_profiles.append(profiles)
        results[domain]={"perplexity":{mode:exp(float(x.mean()/TARGETS)) for mode,x in scores.items()},
                         "changes":changes,"native_support":layer_profiles,
                         "assignment_gate":condition["mean"]>=.01 and condition["paired95"][0]>0 and sum(
                             z>0 for z in condition["seeds"])>=2,
                         "uniform_gate":changes["uniform"]["paired95"][1]<.001}
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"contexts_per_domain":26,"scored_targets_per_context":TARGETS,
                       "results":results})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="phase",required=True)
    for stage,fields in (("freeze",("work","wiki","gov")),("run",("work","model","live")),
                         ("summary",("work","output"))):
        c=sub.add_parser(stage)
        for name in fields:
            c.add_argument(name,type=Path)
        if stage=="run":
            c.add_argument("index",type=int,choices=range(len(SEEDS)))
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.wiki,a.gov)
    elif a.phase=="run":
        run(a.work,a.model,a.live,a.index)
    else:
        summary(a.work,a.output)

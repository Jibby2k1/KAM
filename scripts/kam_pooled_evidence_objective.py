#!/usr/bin/env python3
"""Compare per-presentation and pooled evidence losses at matched token exposure."""

import argparse
import math
from pathlib import Path
from time import perf_counter

from audit_kam_natural_data import digest
from kam_adapter_preservation import SEEDS
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL = "kam-pooled-evidence-objective-v1"
OBJECTIVES = ("per-view", "pooled")
RUNS = [(seed, objective) for seed in SEEDS for objective in OBJECTIVES]
PILOT_FIELDS = ("source_checkpoint_sha256", "initial_adapter_sha256", "training_manifest_sha256",
                "exposure_sha256", "evidence_manifest_sha256", "evidence_exposure_sha256", "teacher_sha256", "parameters")


def name(seed, objective, pilot=False):
    return f"{seed}-{objective}" + ("-pilot" if pilot else "")


def pilot(work):
    rows = [read(work/f"train-{name(SEEDS[0],mode,True)}.json") for mode in OBJECTIVES]
    assert all(row["protocol"]==PROTOCOL and row["history"][-1]["step"]==3 for row in rows)
    assert [row["objective"] for row in rows]==list(OBJECTIVES)
    assert all(rows[0][key]==rows[1][key] for key in PILOT_FIELDS)
    assert rows[0]["parameter_sha256"]!=rows[1]["parameter_sha256"]
    assert all(row["peak_bytes"]<80*1024**3 and all(r["norm"]>0 for r in row["history"]) for row in rows)


def train(root, source, assets, work, seed, objective, *, trial):
    import torch
    from torch.nn import functional as F

    from eval_kam_backbone_shortlist import load
    from kam_evidence_loss import evidence_schedule, LOSS_WEIGHT, PROBE_STEPS
    from kam_live_token_factorial import GPU, PEAK_LR, fingerprint
    from kam_pretrained_adapters import mixed_precision
    from kam_sparse_adapter_training import KL, STEPS, WARMUP, WIDTHS, SparseTrainingAttention, identity, optimizer_state, step_loss
    from train_kam_pretrained import save

    if not trial:
        pilot(work)
    assert torch.cuda.get_device_name()==GPU
    torch.manual_seed(seed)
    model, stack, projection, _, old, runtime = load(root,source,assets,seed,SparseTrainingAttention)
    stack.backend("explicit")
    stack.context(None,False)
    samples, original = identity(assets,seed,old,stack)
    path = assets/f"sparse-teacher-{seed}.pt"
    receipt = read(assets/f"sparse-teacher-{seed}.json")
    assert digest(path)==receipt["sha256"]
    cached = torch.load(path,map_location="cpu",weights_only=True)
    assert original==cached["identity"] and all(receipt[k]==v for k,v in original.items())
    teacher=cached["tape"].cuda()
    del cached
    evidence, manifest, exposure=evidence_schedule(assets,seed)
    signature=original|{"protocol":PROTOCOL,"inference_training":"protected","objective":objective,
                        "evidence_weight":LOSS_WEIGHT,"evidence_manifest_sha256":manifest,
                        "evidence_exposure_sha256":exposure,"teacher_sha256":receipt["sha256"],
                        "kl":KL,"peak_lr":PEAK_LR}
    key=name(seed,objective,trial)
    resume=work/f"resume-{key}.pt"
    parameters,optimizer=optimizer_state(model,stack)
    history,start,elapsed=[],0,0.
    if resume.exists():
        previous=torch.load(resume,map_location="cuda",weights_only=True)
        assert previous["identity"]==signature
        stack.modules.load_state_dict(previous["adapter"])
        optimizer.load_state_dict(previous["optimizer"])
        history,start,elapsed=previous["history"],previous["step"],previous["elapsed"]
        del previous
    samples,evidence=samples.cuda(),evidence.cuda()
    runtime.mode="protected"
    factor=torch.tensor([-1.,1.],device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick=perf_counter()
    final=3 if trial else STEPS
    with runtime.installed():
        for step in range(start+1,final+1):
            progress=max(0,(step-WARMUP)/(STEPS-WARMUP))
            optimizer.param_groups[0]["lr"]=PEAK_LR*min(1,step/WARMUP)*(.1+.45*(1+math.cos(math.pi*progress)))
            optimizer.zero_grad(set_to_none=True)
            nll,kl=step_loss(model,samples[step-1:step],teacher[step-1],step)
            (nll+KL*kl).backward()
            with mixed_precision():
                hidden=model.model(input_ids=evidence[step-1],use_cache=False).last_hidden_state[:,-1]
                logits=F.linear(hidden,projection).float()
            signed=(logits[:,1]-logits[:,0])*factor
            view,pooled=F.softplus(-signed).mean(),F.softplus(-signed.mean())
            loss=view if objective=="per-view" else pooled
            (LOSS_WEIGHT*loss).backward()
            norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            if trial or step in PROBE_STEPS:
                torch.cuda.synchronize()
                elapsed+=perf_counter()-tick
                result={"step":step,"seconds":elapsed,"pg_nll":float(nll.detach()),"kl":float(kl.detach()),
                        "view_nll":float(view.detach()),"pooled_nll":float(pooled.detach()),"norm":float(norm),
                        "slot_magnitude":float((signed[0]-signed[1]).detach().abs()/2),
                        "mean_margin":float(signed.detach().mean())}
                assert all(math.isfinite(v) for v in result.values()) and result["norm"]>0
                history.append(result)
                print(key,result,flush=True)
                save(resume,{"identity":signature,"adapter":stack.modules.state_dict(),"optimizer":optimizer.state_dict(),
                             "step":step,"elapsed":elapsed,"history":history})
                tick=perf_counter()
    fitted=fingerprint(stack.modules.state_dict())
    assert history[-1]["step"]==final and fitted!=signature["initial_adapter_sha256"]
    output=work/f"adapter-{key}.pt"
    save(output,{"identity":signature,"adapter":stack.modules.state_dict(),"step":final})
    write_json(work/f"train-{key}.json",signature|{"history":history,"parameter_sha256":fitted,
                "adapter_sha256":digest(output),"peak_bytes":torch.cuda.max_memory_allocated(),
                "evidence_tokens":2*final*WIDTHS[0],"lm_tokens":final*WIDTHS[0]})


def evaluate(root, source, assets, work, seed, objective):
    import torch

    from eval_kam_backbone_shortlist import load
    from eval_kam_long_sparse import language_score, retrieval_score
    from kam_live_token_factorial import GPU, fingerprint
    from kam_query_window_flash import WindowAttention
    from kam_sparse_adapter_training import ARMS, STEPS, WIDTHS

    assert torch.cuda.get_device_name()==GPU
    key=name(seed,objective)
    path=work/f"adapter-{key}.pt"
    receipt=read(work/f"train-{key}.json")
    assert digest(path)==receipt["adapter_sha256"]
    with torch.inference_mode():
        model,stack,projection,_,old,attention=load(root,source,assets,seed,WindowAttention)
        saved=torch.load(path,map_location="cpu",weights_only=True)
        key_material=saved["identity"]
        assert (key_material["protocol"],key_material["seed"],key_material["objective"],key_material["source_checkpoint_sha256"],
                saved["step"])==(PROTOCOL,seed,objective,old,STEPS)
        assert all(receipt[k]==value for k,value in key_material.items())
        stack.modules.load_state_dict(saved["adapter"])
        assert fingerprint(stack.modules.state_dict())==receipt["parameter_sha256"]
        manifests=[assets/f"{key}-manifest.json" for key in ("transfer","hotpot","replication")]
        assert list(map(digest,manifests))==read(assets/"evidence-manifest.json")["eval_manifest_sha256"]
        speech,hot,fresh=map(read,manifests)
        wiki_manifest=assets/"twowiki-manifest.json"
        wiki=read(wiki_manifest)
        assert wiki["training_manifest_sha256"]==digest(assets/"evidence-manifest.json")
        forbidden=set(read(assets/"evidence-train-documents.json")["ids"])
        outcomes={}
        with attention.installed():
            for width in WIDTHS:
                w=str(width)
                transfer,hotpot,twowiki=[assets/f"{field}-{width}.json" for field in ("transfer","hotpot","twowiki")]
                assert digest(transfer)==speech["fixture"][w]["sha256"] and digest(hotpot)==hot["fixture"][w]["sha256"]
                wiki_fixture=wiki["fixture"][w]
                assert digest(twowiki)==wiki_fixture["sha256"]
                assert all(forbidden.isdisjoint((*r["support_ids"],r["foil_id"],*r["filler_ids"])) for r in wiki_fixture["questions"])
                language, native, cross=map(read,(transfer,hotpot,twowiki))
                available=None
                if width==WIDTHS[-1]:
                    held=assets/"replication-inputs.json"
                    assert digest(held)==fresh["input_sha256"]
                    available=read(held)
                result={}
                for arm in ARMS:
                    attention.mode=arm
                    v={"pg19":language_score(model,stack,language,context=width),
                       "musique":retrieval_score(model,stack,projection,language,context=width),
                       "hotpot":retrieval_score(model,stack,projection,{"retrieval":native},context=width)}
                    if available is not None:
                        v["fresh_hotpot"]=retrieval_score(model,stack,projection,{"retrieval":available},context=width)
                    if arm=="protected":
                        v["twowiki"]=retrieval_score(model,stack,projection,{"retrieval":cross},context=width)
                    result[arm]=v
                outcomes[w]=result
        write_json(work/f"eval-{key}.json",key_material|{"adapter_sha256":receipt["adapter_sha256"],"outcomes":outcomes,
                   "eval_manifests":list(map(digest,(*manifests,wiki_manifest)))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for argument in ("model","source","assets","work"):
        p.add_argument(argument,type=Path)
    p.add_argument("mode",choices=("pilot","train","eval","gate"))
    p.add_argument("task",type=int,choices=range(len(RUNS)))
    a=p.parse_args()
    seed, objective=RUNS[a.task]
    if a.mode=="gate":
        pilot(a.work)
    elif a.mode=="eval":
        evaluate(a.model,a.source,a.assets,a.work,seed,objective)
    else:
        train(a.model,a.source,a.assets,a.work,seed,objective,trial=a.mode=="pilot")

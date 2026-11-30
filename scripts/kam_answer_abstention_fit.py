#!/usr/bin/env python3
"""Train and evaluate three matched answer and abstention objectives on HPG."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from audit_kam_natural_data import stable
from eval_kam_backbone_shortlist import load
from eval_kam_candidate_free_deletion import BATCH, evaluate as generation_score
from eval_kam_long_sparse import language_score
from kam_adapter_preservation import SEEDS, digest
from kam_evidence_loss import PROBE_STEPS
from kam_live_token_factorial import GPU, PEAK_LR, fingerprint
from kam_math_kl_protocol import write_json
from kam_native_sufficiency_fit import warm_start
from kam_pretrained_adapters import mixed_precision
from kam_query_window_flash import WindowAttention
from kam_sparse_adapter_training import ARMS, KL, STEPS, WARMUP, SparseTrainingAttention, identity, optimizer_state, step_loss
from prepare_kam_answer_abstention_fit import AUX_WEIGHT, LAYOUTS, OBJECTIVES, PROTOCOL
from prepare_kam_candidate_free_deletion import DECODE_CAP, PROTOCOL as DELETION, WIDTHS
from prepare_kam_evidence_loss import read
from prepare_kam_long_sparse import load_locked_tokenizer
from train_kam_pretrained import save

RUNS = tuple((seed,arm) for seed in SEEDS for arm in OBJECTIVES)
COEFFICIENTS = {"control":(0.,0.), "answer_only":(1.,0.), "answer_and_abstention":(.5,.5)}
CLASSES = ("present","missing")
MATCHED = ("fit_fixture_sha256","fit_exposure_sha256","teacher_sha256","warm_adapter_sha256",
           "warm_parameter_sha256","training_manifest_sha256","exposure_sha256","aux_weight","labels")


def schedule(work,seed):
    folder = work/"answer-abstention-fit"
    manifest = folder/"manifest.json"
    spec = read(manifest)
    assert spec["protocol"]==PROTOCOL and spec["layouts"]==LAYOUTS and spec["decode_cap"]==DECODE_CAP
    cases=spec["cases"]
    assert len(cases)==54 and {q["depth"] for q in cases}=={2,3}
    order=[(q["id"],status) for q in cases for status in CLASSES]
    panels={}
    for label,width in LAYOUTS.items():
        path=folder/f"tokens-{label}.json"
        assert spec["input_sha256"][label]==digest(path)
        cells=read(path)
        assert order==[(q["id"],q["status"]) for q in cells]
        assert all(len(q["ids"])==width-DECODE_CAP and 1<len(q["target"])<=DECODE_CAP for q in cells)
        panels[label]=cells
    plan=[]
    repeats=STEPS//(2*len(LAYOUTS))
    assert repeats*2*len(LAYOUTS)==STEPS
    for depth in (2,3):
        select=[i for i,item in enumerate(cases) if item["depth"]==depth]
        assert len(select)==27
        select.sort(key=lambda i: stable(f"{PROTOCOL}:case:{seed}:"+cases[i]["id"]))
        for j,label in enumerate(LAYOUTS):
            for n in range(repeats):
                plan.append((select[(j*repeats+n)%len(select)],label,n))
    plan.sort(key=lambda s:stable(f"{PROTOCOL}:step:{seed}:{s}"))
    other=next(i for i,row in enumerate(plan) if LAYOUTS[row[1]]!=LAYOUTS[plan[0][1]])
    plan[1],plan[other]=plan[other],plan[1]
    trace=sha256()
    payload=[]
    for i,label,_ in plan:
        rows=[]
        for item in panels[label][2*i:2*i+2]:
            tokens=torch.zeros(1,LAYOUTS[label],dtype=torch.long)
            target=torch.tensor(item["target"],dtype=torch.long)
            n=len(item["ids"])
            tokens[0,:n]=torch.tensor(item["ids"],dtype=torch.long)
            tokens[0,n:n+len(target)]=target
            trace.update(label.encode())
            trace.update(tokens.numpy().tobytes())
            trace.update(target.numpy().tobytes())
            rows.append((tokens,target,n))
        payload.append((LAYOUTS[label],rows))
    return payload,trace.hexdigest(),digest(manifest)


def pilot_gate(work):
    rows=[read(work/f"answer-abstention-train-{SEEDS[0]}-{x}-pilot.json") for x in OBJECTIVES]
    assert all(all(r[k]==rows[0][k] for k in MATCHED) for r in rows)
    assert [r["coefficients"] for r in rows]==[list(COEFFICIENTS[x]) for x in OBJECTIVES]
    for row in rows:
        assert [r["step"] for r in row["history"]]==[1,2,3]
        assert {r["width"] for r in row["history"]}==set(WIDTHS)
    assert len({row["parameter_sha256"] for row in rows})==len(OBJECTIVES)


def answer_ce(model,tokens,target,n):
    with mixed_precision():
        hidden=model.model(input_ids=tokens,use_cache=False).last_hidden_state
        logits=model.lm_head(hidden[:,n-1:n-1+target.numel()])[0].float()
    return F.cross_entropy(logits,target)


def train(root,source,work,index,*,pilot=False):
    seed,arm=RUNS[index]
    if not pilot:
        pilot_gate(work)
    plan,exposure,fixture=schedule(work,seed)
    model,stack,_,_,checkpoint,attention=load(root,source,work,seed,SparseTrainingAttention)
    stack.backend("explicit")
    stack.context(None,False)
    attention.mode="protected"
    windows,init=identity(work,seed,checkpoint,stack)
    tape=work/f"sparse-teacher-{seed}.pt"
    receipt=read(work/f"sparse-teacher-{seed}.json")
    assert digest(tape)==receipt["sha256"]
    frozen=torch.load(tape,map_location="cpu",weights_only=True)
    assert frozen["identity"]==init
    teacher=frozen["tape"].cuda()
    del frozen
    warm_sha,warm_params=warm_start(work,seed,checkpoint,stack)
    name=f"{seed}-{arm}" + ("-pilot" if pilot else "")
    coefficients=COEFFICIENTS[arm]
    tags=init | {"protocol":PROTOCOL,"objective":arm,"coefficients":list(coefficients),
        "fit_fixture_sha256":fixture,"fit_exposure_sha256":exposure,"teacher_sha256":receipt["sha256"],
        "warm_adapter_sha256":warm_sha,"warm_parameter_sha256":warm_params,"aux_weight":AUX_WEIGHT,
        "labels":"publisher canonical short answer or exact INSUFFICIENT with EOT",
        "fit_widths":list(WIDTHS),"lm_kl":KL,"peak_lr":PEAK_LR}
    parameters,optimizer=optimizer_state(model,stack)
    restart=work/f"answer-abstention-restart-{name}.pt"
    first,elapsed,history=0,0.,[]
    if restart.is_file():
        saved=torch.load(restart,map_location="cuda",weights_only=True)
        assert saved["identity"]==tags
        stack.modules.load_state_dict(saved["adapter"])
        optimizer.load_state_dict(saved["optimizer"])
        first,elapsed,history=saved["step"],saved["elapsed"],saved["history"]
        del saved
    windows=windows.cuda()
    end=3 if pilot else STEPS
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    with attention.installed():
        for i in range(first+1,end+1):
            phase=max(0,(i-WARMUP)/(STEPS-WARMUP))
            optimizer.param_groups[0]["lr"]=PEAK_LR*min(1,i/WARMUP)*(.1+.45*(1+math.cos(math.pi*phase)))
            optimizer.zero_grad(set_to_none=True)
            lm,kl=step_loss(model,windows[i-1:i],teacher[i-1],i)
            (lm+KL*kl).backward()
            width,records=plan[i-1]
            ce=[]
            for coefficient,(tokens,target,n) in zip(coefficients,records,strict=True):
                cost=answer_ce(model,tokens.cuda(),target.cuda(),n)
                (AUX_WEIGHT*coefficient*cost).backward()
                ce.append(cost.detach())
            norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            if pilot or i in PROBE_STEPS:
                torch.cuda.synchronize()
                elapsed+=perf_counter()-start
                report={"step":i,"width":width,"seconds":elapsed,"lm":float(lm.detach()),
                        "kl":float(kl.detach()),"answer_ce":float(ce[0]),"abstain_ce":float(ce[1]),
                        "preclip_norm":float(norm)}
                assert all(math.isfinite(r) for r in report.values()) and report["preclip_norm"]>0.
                history.append(report)
                save(restart,{"identity":tags,"step":i,"elapsed":elapsed,"history":history,
                              "adapter":stack.modules.state_dict(),"optimizer":optimizer.state_dict()})
                print(name,report,flush=True)
                start=perf_counter()
    assert history[-1]["step"]==end
    parameter_hash=fingerprint(stack.modules.state_dict())
    assert parameter_hash!=warm_params
    artifact=work/f"answer-abstention-adapter-{name}.pt"
    save(artifact,{"identity":tags,"step":end,"adapter":stack.modules.state_dict()})
    write_json(work/f"answer-abstention-train-{name}.json",tags | {"parameter_sha256":parameter_hash,
        "adapter_sha256":digest(artifact),"peak_bytes":torch.cuda.max_memory_allocated(),"history":history})


def load_trained(root,source,work,index,attention_class=WindowAttention, *, expected_device=GPU):
    seed,objective=RUNS[index]
    name=f"{seed}-{objective}"
    model,stack,_,_,checkpoint,attention=load(root,source,work,seed,attention_class,expected_device=expected_device)
    artifact=work/f"answer-abstention-adapter-{name}.pt"
    fit_path=work/f"answer-abstention-train-{name}.json"
    fit=read(fit_path)
    saved=torch.load(artifact,map_location="cpu",weights_only=True)
    tags=saved["identity"]
    assert saved["step"]==STEPS and all(fit[k]==v for k,v in tags.items())
    assert fit["adapter_sha256"]==digest(artifact)
    assert (tags["protocol"],tags["seed"],tags["objective"],tags["source_checkpoint_sha256"])==(
        PROTOCOL,seed,objective,checkpoint)
    assert tags["fit_fixture_sha256"]==digest(work/"answer-abstention-fit"/"manifest.json")
    stack.modules.load_state_dict(saved["adapter"])
    assert fingerprint(stack.modules.state_dict())==fit["parameter_sha256"]
    return name,model,stack,attention,tags | {"fit_receipt_sha256":digest(fit_path),"adapter_sha256":fit["adapter_sha256"]}


@torch.inference_mode()
def evaluate(root,source,work,index,width,shard):
    name,model,stack,attention,metadata=load_trained(root,source,work,index)
    folder=work/"candidate-free-deletion"
    path=folder/"manifest.json"
    spec=read(path)
    fit=read(work/"answer-abstention-fit"/"manifest.json")
    tokenizer,lock=load_locked_tokenizer(root)
    assert spec["protocol"]==DELETION and spec["tokenizer_sha256"]==digest(lock)
    assert digest(path)==fit["reference_sha256"]["exact"] and spec["decode_cap"]==DECODE_CAP
    data=folder/f"tokens-{width}.json"
    assert digest(data)==spec["input_sha256"][str(width)]
    rows=read(data)
    assert [(r["id"],r["status"]) for r in rows]==[(r["id"],s) for r in spec["cases"] for s in CLASSES]
    assert len(rows)==120
    length=120//(3 if width==8192 else 1)
    chunk=rows[shard*length:(shard+1)*length]
    assert len(chunk)==length
    with attention.installed():
        result={policy:generation_score(model,stack,attention,tokenizer,chunk,policy,width) for policy in ARMS}
    write_json(work/f"answer-abstention-eval-{name}-{width}-{shard}.json",metadata | {
        "test_fixture_sha256":digest(path),"width":width,"shard":shard,"batch":BATCH,
        "decode_cap":DECODE_CAP,"results":result})


@torch.inference_mode()
def evaluate_pg19(root,source,work,index):
    name,model,stack,attention,metadata=load_trained(root,source,work,index)
    path=work/"transfer-manifest.json"
    spec=read(path)
    outcome={}
    with attention.installed():
        for width in WIDTHS:
            pg19=work/f"transfer-{width}.json"
            assert digest(pg19)==spec["fixture"][str(width)]["sha256"]
            values=read(pg19)
            for arm in ARMS:
                attention.mode=arm
                outcome.setdefault(arm,{})[str(width)]=language_score(model,stack,values,context=width)
    write_json(work/f"answer-abstention-pg19-{name}.json",metadata | {
        "pg19_fixture_sha256":digest(path),"results":outcome})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","source","work"):
        p.add_argument(k,type=Path)
    p.add_argument("mode",choices=("pilot","train","evaluate","pg19"))
    p.add_argument("index",type=int,choices=range(len(RUNS)))
    p.add_argument("--width",type=int,choices=WIDTHS)
    p.add_argument("--shard",type=int,choices=range(3),default=0)
    a=p.parse_args()
    assert torch.cuda.get_device_name()==GPU
    if a.mode=="evaluate":
        assert a.width in WIDTHS and (a.width==8192 or a.shard==0)
        evaluate(a.root,a.source,a.work,a.index,a.width,a.shard)
    elif a.mode=="pg19":
        evaluate_pg19(a.root,a.source,a.work,a.index)
    else:
        assert a.mode!="pilot" or a.index<len(OBJECTIVES)
        train(a.root,a.source,a.work,a.index,pilot=a.mode=="pilot")

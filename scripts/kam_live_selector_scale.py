#!/usr/bin/env python3
"""Continue matched live-token adapters on longer, separately pinned books."""

import argparse
from hashlib import sha256
from math import cos, exp, isfinite, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from audit_kam_natural_data import digest
from kam_adapter_preservation import SEEDS, layers_for, load_registered_model, model_identity
from kam_live_token_factorial import GPU, KL, LiveTokenStack, fingerprint
from kam_math_kl_protocol import write_json
from kam_pretrained_adapters import mixed_precision
from kam_shared_teacher_prefix import reuse_prefix
from prepare_kam_live_scale import PROTOCOL, SCORE_WIDTH, STEPS, TARGETS, WIDTH
from prepare_kam_qasper_sufficiency import read
from train_kam_adapter_preservation import KL_STRIDE, losses
from train_kam_pretrained import save

ARMS = ("soft-linear", "top4-linear")
RUNS = tuple((seed, arm) for seed in SEEDS for arm in ARMS)
CHECKPOINTS = (0, 128, 512, STEPS)
PILOT_STEPS = 4
BATCH = 2
PEAK_LR = 2e-5
WARMUP = 32
SOURCE = Path(__file__)


def checked_inputs(work, root=None):
    lock=work/"scale-input-lock.json"
    spec=read(lock)
    assert (spec["protocol"],spec["train_context"],spec["score_context"],spec["train_steps"],spec["targets_per_window"])==(
        PROTOCOL,WIDTH,SCORE_WIDTH,STEPS,TARGETS)
    assert spec["pg19-source_sha256"]==digest(work/"pg19-source.json")
    if root is not None:
        assert torch.cuda.get_device_name()==GPU
        assert spec["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    return lock,spec


def tokens(work,spec,split):
    path=work/f"{split}.u32"
    section=spec["partitions"][split]
    assert digest(path)==section["sha256"]
    width=WIDTH if split=="train" else SCORE_WIDTH
    data=np.fromfile(path,dtype="<u4").astype(np.int32).reshape(-1,width+1)
    assert len(data)==section["windows"]==sum(len(row["starts"]) for row in section["books"])
    return torch.from_numpy(data).cuda()


def checkpoint(work,old,name,step):
    return old/f"adapter-{name}-64.pt" if step==0 else work/f"scale-adapter-{name}-{step}.pt"


def load_initial(work,root,old,index):
    lock,spec=checked_inputs(work,root)
    seed,arm=RUNS[index]
    name=f"{seed}-{arm}"
    pin=spec["checkpoint_pins"][name]
    prior=checkpoint(work,old,name,0)
    assert pin["train_sha256"]==digest(old/f"train-{name}.json") and pin["adapter_sha256"]==digest(prior)
    initial=torch.load(prior,map_location="cpu",weights_only=True)
    original=initial["identity"]
    assert initial["step"]==64 and (original["seed"],original["arm"])==(seed,arm)
    model,_=load_registered_model(root)
    assert tuple(model_identity(root)[:2])==(original["model"],original["revision"])
    assert original["model_fingerprints"]==(root/"model-sha256.txt").read_text()
    stack=LiveTokenStack(model,seed,arm)
    stack.modules.load_state_dict(initial["adapter"])
    return (lock,spec,model,stack,name,seed,arm,pin,original)


def fit(work,root,old,index,pilot=False):
    lock,spec,model,stack,name,seed,arm,pin,original=load_initial(work,root,old,index)
    exposure=np.random.default_rng(seed+734921).permutation(spec["partitions"]["train"]["windows"])
    exposure=exposure[:BATCH*STEPS].astype("<i8").reshape(STEPS,BATCH)
    exposure_sha=sha256(exposure.tobytes()).hexdigest()
    schedule=torch.from_numpy(exposure).cuda()
    data=tokens(work,spec,"train")
    params=list(stack.modules.parameters())
    identity={"protocol":PROTOCOL,"manifest_sha256":digest(lock),"source_sha256":digest(SOURCE),
        "seed":seed,"arm":arm,"layers":layers_for(model),"initial_checkpoint":pin,
        "matches_prior_exposure":original["exposure_sha256"],"exposure_sha256":exposure_sha,
        "adapted_parameters":sum(p.numel() for p in params),"kl":KL,"peak_lr":PEAK_LR,
        "gpu":GPU,"torch":str(torch.__version__),"cuda":torch.version.cuda,"width":WIDTH,"batch":BATCH}
    assert identity["adapted_parameters"]==original["parameters"]==2170880
    if not pilot:
        pilots=[read(work/f"scale-pilot-{k}.json") for k in range(2)]
        assert all(r["identity"]["manifest_sha256"]==identity["manifest_sha256"] and
                   r["identity"]["source_sha256"]==identity["source_sha256"] and r["gate"] for r in pilots)
        assert pilots[0]["identity"]["exposure_sha256"]==pilots[1]["identity"]["exposure_sha256"]
    optim=torch.optim.AdamW(params,lr=PEAK_LR,weight_decay=.01,fused=True)
    restart=work/f"scale-restart-{name}.pt"
    first=fingerprint(stack.modules.state_dict()) if pilot else None
    initial_step,elapsed,history=0,0.,[]
    if not pilot and restart.exists():
        state=torch.load(restart,map_location="cuda",weights_only=True)
        assert state["identity"]==identity
        stack.modules.load_state_dict(state["adapter"])
        optim.load_state_dict(state["optimizer"])
        initial_step,elapsed,history=state["step"],state["seconds"],state["history"]
        del state
    stop=PILOT_STEPS if pilot else STEPS
    torch.cuda.synchronize()
    began=perf_counter()
    diagnostics=[]
    for step in range(initial_step+1,stop+1):
        progress=max(0,(step-WARMUP)/(STEPS-WARMUP))
        optim.param_groups[0]["lr"]=PEAK_LR*min(1,step/WARMUP)*(.1+.45*(1+cos(pi*progress)))
        optim.zero_grad(set_to_none=True)
        packed=data[schedule[step-1]].long()
        with reuse_prefix(model,stack,identity["layers"][0]),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            ce,kl=losses(model,stack,packed,KL,(step-1)%KL_STRIDE)
            (ce+KL*kl).backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optim.step()
        if pilot:
            diagnostics.append({"step":step,"ce":float(ce.detach()),"kl":float(kl.detach()),"grad":float(norm)})
        elif step%64==0:
            torch.cuda.synchronize()
            seconds=elapsed+perf_counter()-began
            print(name,step,float(ce.detach()),float(kl.detach()),round(seconds,3),flush=True)
            if step in CHECKPOINTS:
                state=stack.modules.state_dict()
                artifact=checkpoint(work,old,name,step)
                save(artifact,{"identity":identity,"step":step,"adapter":state})
                history.append({"step":step,"seconds":seconds,"checkpoint_sha256":digest(artifact)})
                save(restart,{"identity":identity,"adapter":state,"optimizer":optim.state_dict(),
                              "step":step,"seconds":seconds,"history":history})
    maxmem=torch.cuda.max_memory_allocated()
    if pilot:
        torch.cuda.synchronize()
        seconds=perf_counter()-began
        changed=fingerprint(stack.modules.state_dict())!=first
        limits=torch.cuda.get_device_properties(0).total_memory
        gate=changed and maxmem<.88*limits and all(all(isfinite(v) for v in q.values()) and q["grad"]>0 for q in diagnostics)
        write_json(work/f"scale-pilot-{index}.json",{"identity":identity,"steps":diagnostics,"peak_bytes":maxmem,
            "device_memory_bytes":limits,"parameters_changed":changed,"seconds":seconds,"gate":gate})
        assert gate,"Training numerical or memory pilot rejected"
    else:
        assert [r["step"] for r in history]==list(CHECKPOINTS[1:])
        write_json(work/f"scale-fit-{name}.json",{"identity":identity,"history":history,"peak_bytes":maxmem,
            "scored_train_tokens":STEPS*WIDTH*BATCH})


def evaluate(work,root,old,index,split):
    lock,spec,model,stack,name,seed,arm,pin,_=load_initial(work,root,old,index)
    fit_path=work/f"scale-fit-{name}.json"
    fit_info=read(fit_path)
    assert fit_info["identity"]["manifest_sha256"]==digest(lock)
    data=tokens(work,spec,split)
    books=spec["partitions"][split]["books"]
    groups=np.repeat(np.arange(len(books)),[len(m["starts"]) for m in books])
    assert len(groups)==len(data)
    stage=work/"scale-validation-selection.json"
    options=CHECKPOINTS
    selection=None
    if split=="test":
        picked=read(stage)
        assert picked["manifest_sha256"]==digest(lock) and picked["source_sha256"]==digest(SOURCE)
        assert picked["validation_sha256"][f"scale-validation-{name}"]==digest(work/f"scale-validation-{name}.json")
        options=tuple(sorted({0,STEPS,picked["selected_common_step"]}))
        selection=digest(stage)
    records={0:pin["adapter_sha256"],**{r["step"]:r["checkpoint_sha256"] for r in fit_info["history"]}}
    result={}
    with torch.inference_mode(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for step in options:
            artifact=checkpoint(work,old,name,step)
            assert digest(artifact)==records[step]
            saved=torch.load(artifact,map_location="cpu",weights_only=True)
            assert saved["step"]==(step or 64)
            stack.modules.load_state_dict(saved["adapter"])
            stack.modules.eval()
            state_hash=fingerprint(stack.modules.state_dict())
            assert state_hash==fingerprint(saved["adapter"])
            scores=[]
            torch.cuda.synchronize()
            began=perf_counter()
            # Exit autocast before loading another checkpoint. Its cache stores
            # reduced-precision copies keyed by the same parameter objects.
            with mixed_precision():
                for at in range(0,len(data),BATCH):
                    packed=data[at:at+BATCH].long()
                    hidden=model.model(input_ids=packed[:,:-1],use_cache=False).last_hidden_state[:,-TARGETS:]
                    nll=F.cross_entropy(model.lm_head(hidden).float().transpose(1,2),packed[:,-TARGETS:],reduction="none")
                    scores.extend(nll.double().sum(dim=-1).tolist())
            nll=np.asarray(scores)
            assert len(nll)==len(data) and np.isfinite(nll).all()
            result[str(step)]={"nll_by_book":np.bincount(groups,weights=nll,minlength=len(books)).tolist(),
                "checkpoint_sha256":records[step],"state_sha256":state_hash,"seconds":perf_counter()-began}
            print(name,split,step,float(nll.sum()/(len(data)*TARGETS)),flush=True)
    if split=="validation":
        assert len({r["state_sha256"] for r in result.values()})==len(options)
        assert len({tuple(r["nll_by_book"]) for r in result.values()})>1,"Validation readouts did not change between fits"
    write_json(work/f"scale-{split}-{name}.json",{"protocol":PROTOCOL,"gpu":GPU,"seed":seed,"arm":arm,
        "manifest_sha256":digest(lock),"source_sha256":digest(SOURCE),"fit_sha256":digest(fit_path),
        "selection_sha256":selection,"targets":len(data)*TARGETS,"results":result})


def collect(work,split):
    lock,spec=checked_inputs(work)
    ids=spec["partitions"][split]["books"]
    counts=np.array([len(r["starts"])*TARGETS for r in ids])
    archive,all_scores,train_info={}, {},{}
    for seed,arm in RUNS:
        name=f"{seed}-{arm}"
        path=work/f"scale-{split}-{name}.json"
        fit=work/f"scale-fit-{name}.json"
        d=read(path)
        f=read(fit)
        train_info[name]=f
        assert (d["protocol"],d["seed"],d["arm"],d["gpu"],d["manifest_sha256"],d["source_sha256"])==(
            PROTOCOL,seed,arm,GPU,digest(lock),digest(SOURCE))
        assert d["fit_sha256"]==digest(fit) and d["targets"]==int(counts.sum())
        assert d["selection_sha256"]==(digest(work/"scale-validation-selection.json") if split=="test" else None)
        archive[path.stem]=digest(path)
        checked={step:np.asarray(r["nll_by_book"]) for step,r in d["results"].items()}
        assert all("state_sha256" in r for r in d["results"].values())
        if split=="validation":
            assert len({r["state_sha256"] for r in d["results"].values()})==len(CHECKPOINTS)
            assert any(not np.array_equal(v,checked["0"]) for v in checked.values())
        assert all(v.shape==counts.shape and np.isfinite(v).all() and np.all(v[counts==0]==0) for v in checked.values())
        all_scores[seed,arm]={step:v[counts>0] for step,v in checked.items()}
    for seed in SEEDS:
        a,b=(train_info[f"{seed}-{arm}"]["identity"] for arm in ARMS)
        assert all(a[k]==b[k] for k in ("layers","matches_prior_exposure","exposure_sha256","adapted_parameters",
                                        "kl","peak_lr","gpu","torch","cuda","width","batch"))
    return lock,counts[counts>0],archive,all_scores,train_info


def selection(work):
    lock,counts,archive,scores,_=collect(work,"validation")
    mean={str(step):float(np.mean([s[str(step)].sum()/counts.sum() for s in scores.values()]))
          for step in CHECKPOINTS}
    step=min(CHECKPOINTS,key=lambda t:(mean[str(t)],t))
    write_json(work/"scale-validation-selection.json",{"protocol":PROTOCOL,"source_sha256":digest(SOURCE),
        "manifest_sha256":digest(lock),"validation_sha256":archive,"mean_validation_nll":mean,"selected_common_step":step})


def summary(work):
    from eval_kam_live_policy_swap import estimate

    lock,counts,archive,data,fits=collect(work,"test")
    val_path=work/"scale-validation-selection.json"
    decision=read(val_path)
    raw={p.stem:digest(p) for p in (lock,val_path,work/"pg19-source.json",*(work/f"scale-pilot-{i}.json" for i in range(2)),
          *(work/f"scale-fit-{s}-{a}.json" for s,a in RUNS))}
    raw.update(archive)
    raw.update(decision["validation_sha256"])
    test={}
    for step in ("0",str(STEPS),str(decision["selected_common_step"])):
        a,b=(np.stack([data[s,r][step] for s in SEEDS]) for r in ARMS)
        test[step]={"soft_ppl":exp(float(a.mean(axis=0).sum()/counts.sum())),
              "top4_ppl":exp(float(b.mean(axis=0).sum()/counts.sum())),
              "hard_vs_soft":estimate(b-a,counts,exp_transform=True)}
    initial=[np.stack([data[s,r]["0"] for s in SEEDS]) for r in ARMS]
    final=[np.stack([data[s,r][str(STEPS)] for s in SEEDS]) for r in ARMS]
    paired=estimate((final[1]-initial[1])-(final[0]-initial[0]),counts,exp_transform=True)
    primary=test[str(STEPS)]["hard_vs_soft"]
    gates={"fixed_final_one_percent_superiority":primary["mean"]<=-.01 and primary["paired95"][1]<0 and
                sum(x<0 for x in primary["seeds"])>=2,
           "widened_hard_advantage":paired["mean"]<=-.005 and paired["paired95"][1]<0}
    return {"protocol":PROTOCOL,"books":len(counts),"scored_targets":int(counts.sum()),"context":SCORE_WIDTH,
        "train_scale":{"updates":STEPS,"additional_tokens":STEPS*WIDTH*BATCH,"training_context":WIDTH},
        "raw_sha256":raw,"validation_selection":decision,"test":test,"gates":gates,"change_in_hard_advantage":paired,
        "arm_change":{"soft":estimate(final[0]-initial[0],counts,True),"top4":estimate(final[1]-initial[1],counts,True)},
        "training_rates":{k:STEPS*WIDTH*BATCH/f["history"][-1]["seconds"] for k,f in fits.items()}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    stages=parser.add_subparsers(dest="stage",required=True)
    for mode in ("pilot","fit","validation","test","selection","summary"):
        command=stages.add_parser(mode)
        command.add_argument("work",type=Path)
        if mode in ("pilot","fit","validation","test"):
            command.add_argument("root",type=Path)
            command.add_argument("old",type=Path)
            command.add_argument("index",type=int,choices=range(len(RUNS)))
        if mode=="summary":
            command.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.stage in ("pilot","fit"):
        fit(args.work,args.root,args.old,args.index,args.stage=="pilot")
    elif args.stage in ("validation","test"):
        evaluate(args.work,args.root,args.old,args.index,args.stage)
    elif args.stage=="selection":
        selection(args.work)
    else:
        write_json(args.output,summary(args.work))

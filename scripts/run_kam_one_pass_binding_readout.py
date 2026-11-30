#!/usr/bin/env python3
"""Fit and evaluate an order-centered affine readout on frozen title prompts."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest
from kam_math_kl_protocol import write_json
from run_kam_evidence_binding import GPU, fixture, read

PROTOCOL = "kam-one-pass-binding-readout-v1"
DEVELOPMENT = ("train", "validation")
TEST = ("hotpot-unseen-train", "twowiki-controlled")
ARMS = ("per-view", "pooled", "center-penalty")
RIDGES = (.0001, .001, .01, .1)
PENALTIES = (.1, 1., 10.)
BATCH = 32
DIM = 4096


def appendix(tokenizer, row, view, reverse):
    keys=row["keys"][::(-1 if reverse else 1)]
    titles="\n".join(f"{label}: {k['name']}" for label,k in zip("AB",keys,strict=True))
    message=("Select the candidate that the request refers to. Use the assignment note and candidate titles. "
             f"Reply with A or B.\n\nTask and assignment\n{view['query']}\n\nCandidate titles\n{titles}\n\nChoice:")
    conversation=tokenizer.apply_chat_template([{"role":"user","content":message}],tokenize=False,
                                                add_generation_prompt=True)
    return tokenizer.encode(conversation,add_special_tokens=False)


def representation(root, binding, panel):
    import torch

    from eval_kam_pretrained import pad
    from kam_adapter_preservation import load_registered_model, model_identity

    mark=binding/"frozen"/"binding-manifest.json"
    spec=read(mark)
    assert torch.cuda.get_device_name()==GPU
    cases=fixture(binding,spec,panel)
    model,tokenizer=load_registered_model(root)
    tokenizer_digest=digest(root/"model"/"tokenizer.json")
    letter=[tokenizer.encode(x,add_special_tokens=False) for x in "AB"]
    assert all(len(v)==1 for v in letter) and letter[0]!=letter[1]
    letter=[x[0] for x in letter]
    layouts=[]
    target=[]
    for case in cases:
        for view in case["views"]:
            target.append(view["gold"])
            layouts.append([appendix(tokenizer,case,view,reverse) for reverse in (0,1)])
    assert len(layouts)==4*len(cases) and max(len(t) for x in layouts for t in x)<=384

    def capture(items):
        data,mask=pad(items,tokenizer.pad_token_id)
        indices=(mask.long().cumsum(-1)-1).clamp_min(0)
        h=model.model(input_ids=data,attention_mask=mask,position_ids=indices,use_cache=False).last_hidden_state[:,-1]
        assert h.shape==(len(items),DIM) and h.dtype==torch.bfloat16
        score=model.lm_head(h)[:,letter].float()
        return h,score[:,1]-score[:,0]

    n=len(layouts)
    remaining=sorted(range(n),key=lambda i:(max(map(len,layouts[i])),i))
    h=np.empty((n,2,DIM),dtype=np.float32)
    raw=np.empty((n,2),dtype=np.float32)
    with torch.inference_mode():
        for offset in range(0,n,BATCH//2):
            samples=remaining[offset:offset+BATCH//2]
            inputs=[t for i in samples for t in layouts[i]]
            vector, before=capture(inputs)
            h[samples]=vector.float().cpu().numpy().reshape(len(samples),2,DIM)
            raw[samples]=before.cpu().numpy().reshape(len(samples),2)
        warm=remaining[len(remaining)//4:len(remaining)//4+16]
        comparisons={}
        for arity in (1,2):
            rows=[ids for j,i in enumerate(warm) for ids in (layouts[i] if arity==2 else [layouts[i][j%2]])]
            for _ in range(3):
                capture(rows)
            times=[]
            for _ in range(9):
                torch.cuda.synchronize()
                began=perf_counter()
                capture(rows)
                torch.cuda.synchronize()
                times.append((perf_counter()-began)*1000)
            comparisons[str(arity)]=times
    signs=np.asarray(target,dtype=np.int8)*2-1
    assert np.isfinite(h).all() and np.isfinite(raw).all()
    return h,raw,signs,{"model":list(model_identity(root)[:2]),"protocol":PROTOCOL,"panel":panel,"groups":len(cases),
                        "binding_manifest_sha256":digest(mark),"source_sha256":digest(Path(__file__)),
                        "tokenizer_sha256":tokenizer_digest,"latency_16_requests_ms":comparisons}


def capture_dev(root,binding,work,panel):
    h, scores, signs, meta=representation(root,binding,panel)
    file=work/f"features-{panel}.npz"
    np.savez(file,hidden=h,raw=scores,signs=signs)
    write_json(work/f"features-{panel}.json",meta|{"npz_sha256":digest(file)})


def data(work,binding,panel):
    results=read(work/f"features-{panel}.json")
    path=work/f"features-{panel}.npz"
    assert results["protocol"]==PROTOCOL and results["panel"]==panel
    assert results["binding_manifest_sha256"]==digest(binding/"frozen"/"binding-manifest.json")
    assert results["npz_sha256"]==digest(path)
    array=np.load(path,allow_pickle=False)
    return array["hidden"],array["raw"],array["signs"],results


def both_directions(scores, sign):
    return scores * np.column_stack((sign,-sign))


def test_metrics(values):
    wins=values>0
    complete=wins.reshape(-1,4,2).all(axis=(1,2))
    return {"strict_quartet":float(complete.mean()),"single_view":float(wins.mean()),
            "nll":float(np.logaddexp(0,-values).mean()),
            "mean_abs_center":float(np.abs(values[:,0]-values[:,1]).mean()/2),
            "mean_gold_mirror":float(values.mean())}


def best_offset(raw,sign):
    a=np.where(np.column_stack((sign,-sign))<0,raw,-np.inf).reshape(-1,8).max(axis=1)
    b=np.where(np.column_stack((sign,-sign))>0,raw,np.inf).reshape(-1,8).min(axis=1)
    samples=np.unique(np.concatenate((a,b,[0])).astype(np.float64))
    steps=np.sort(np.concatenate((samples,(samples[:-1]+samples[1:])/2)))
    counts=[int(((a<t)&(t<b)).sum()) for t in steps]
    return min((float(t) for t,c in zip(steps,counts,strict=True) if c==max(counts)),key=lambda t:(abs(t),t))


def train(work,binding):
    from scipy.optimize import minimize
    from scipy.special import expit

    train_h,_,signal,pin=data(work,binding,"train")
    val_h,val_scores,val_sign,val_pin=data(work,binding,"validation")
    assert pin["model"]==val_pin["model"] and pin["tokenizer_sha256"]==val_pin["tokenizer_sha256"]
    assert len(train_h)==4*768 and len(val_h)==4*160
    train_h, val_h = train_h.astype(np.float64), val_h.astype(np.float64)
    center=train_h.mean(axis=1)
    origin=center.mean(axis=0)
    x_center=center-origin
    x_delta=(train_h[:,0]-train_h[:,1])/2
    scale=float(np.sqrt(np.mean(np.sum(x_center*x_center+x_delta*x_delta,axis=-1))))
    assert scale>0
    x_center/=scale
    pooled=(x_delta/scale)*signal[:,None]
    views=((train_h-origin)/scale)*np.column_stack((signal,-signal))[...,None]
    views=views.reshape(-1,DIM)
    v=(val_h-origin)/scale

    def fit(x, gamma, ridge):
        def objective(w):
            s=x@w
            shape=np.logaddexp(0,-s).mean()+.5*ridge*np.dot(w,w)
            grad=-(expit(-s)@x)/len(x)+ridge*w
            if gamma:
                score=x_center@w
                shape+=.5*gamma*np.mean(score*score)
                grad+=gamma*(score@x_center)/len(x_center)
            return float(shape),grad
        opt=minimize(objective,np.zeros(DIM),method="L-BFGS-B",jac=True,
                     options={"maxiter":750,"gtol":1e-10,"ftol":1e-14})
        residual=float(np.linalg.norm(opt.jac))
        assert opt.success and residual<1e-6,(str(opt.message),residual)
        return opt.x,residual

    all_settings={}
    selected={}
    for arm in ARMS:
        grid=[]
        objective=views if arm=="per-view" else pooled
        for gamma in PENALTIES if arm=="center-penalty" else (0.,):
            for ridge in RIDGES:
                w,residual=fit(objective,gamma,ridge)
                results=test_metrics(both_directions(v@w,val_sign))
                record={"ridge":ridge,"gamma":gamma,"gradient_norm":residual,
                        "weight_norm":float(np.linalg.norm(w)),"validation":results}
                print(arm,record,flush=True)
                grid.append((record,w))
        best, w=min(grid,key=lambda p:(-p[0]["validation"]["strict_quartet"],p[0]["validation"]["nll"],
                                       p[0]["gamma"],p[0]["ridge"]))
        all_settings[arm]=[r for r,_ in grid]
        selected[arm]=best|{"bias":float(-origin@(w/scale)),"weight":(w/scale).tolist()}
    write_json(work/"readout-lock.json",
               {"protocol":PROTOCOL,"binding_manifest_sha256":pin["binding_manifest_sha256"],
                "fit_features_sha256":pin["npz_sha256"],"val_features_sha256":val_pin["npz_sha256"],
                "global_offset":best_offset(val_scores,val_sign),"model":pin["model"],"scale":scale,
                "grid":all_settings,"selected":selected})


def score(root,binding,work,panel):
    h,raw,sign,meta=representation(root,binding,panel)
    lock_path=work/"readout-lock.json"
    lock=read(lock_path)
    assert lock["protocol"]==PROTOCOL and meta["model"]==lock["model"]
    assert meta["binding_manifest_sha256"]==lock["binding_manifest_sha256"]
    shifted=raw-lock["global_offset"]
    all_scores={"vocabulary":both_directions(raw,sign),"constant":both_directions(shifted,sign)}
    pooled=all_scores["vocabulary"].mean(axis=1,keepdims=True)
    all_scores["two-pass"]=np.repeat(pooled,2,axis=1)
    for arm in ARMS:
        w=lock["selected"][arm]
        margin=np.einsum("ijk,k->ij",h,np.array(w["weight"]))+w["bias"]
        all_scores[arm]=both_directions(margin,sign)
    write_json(work/f"readout-{panel}.json",meta|{"selection_sha256":digest(lock_path),
                    "scores":{arm:array.tolist() for arm,array in all_scores.items()}})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("binding",type=Path)
    parser.add_argument("work",type=Path)
    parser.add_argument("mode",choices=("encode","fit","score"))
    parser.add_argument("panel",nargs="?")
    a=parser.parse_args()
    if a.mode=="fit":
        train(a.work,a.binding)
    elif a.mode=="encode":
        assert a.panel in DEVELOPMENT
        capture_dev(a.root,a.binding,a.work,a.panel)
    else:
        assert a.panel in TEST and (a.work/"readout-lock.json").is_file()
        score(a.root,a.binding,a.work,a.panel)

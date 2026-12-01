#!/usr/bin/env python3
"""Matched exact-zero SGD and AdamW with transparent minibatch composition changes."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import runpy
from statistics import median

import numpy as np
import torch
import torch.nn.functional as F


ROOT=Path(__file__).resolve().parent
LOCK=ROOT/"lock.json"
MODELS=("whole_quartets","equal_class_shuffle","unrestricted_shuffle")
STEPS=96
GROUPS=48
VIEWS=GROUPS*4
BATCH=48
EPOCHS=24
AGES=(0,1,2,4,8,16,32,64,96)
OPTIMIZERS={"SGD":.12,"AdamW":.03}
DEPS={"binding":"ecf82af568caeb1c628604ed4b8ae5528f2fff7e7e5b09919fa20a3ea5226fc6",
      "zero":"40aa65108c7d985e69df9f3b125bdbf5797c8355a7d5d04d89082a0667a3d9cf"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path,data):
    with path.open("x") as f:
        f.write(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")


def source(binding,zero):
    assert digest(binding)==DEPS["binding"] and digest(zero)==DEPS["zero"]
    fit,exact=runpy.run_path(str(binding)),runpy.run_path(str(zero))
    assert fit["WIDTH"]==8 and fit["FEATURES"]==12 and fit["DTYPE"]==torch.float64
    return fit,exact


def freeze(binding,zero):
    prior,_=source(binding,zero)
    assert not LOCK.exists()
    write(LOCK,{"protocol":"kam-generated-silu-exact-zero-minibatch-composition-v1","source_deps_sha256":DEPS,
        "protocol_sha256":digest(ROOT/"protocol.json"),"runner_sha256":digest(Path(__file__)),
        "seeds":list(prior["SEEDS"]),"numeric_dtype":"float64","numpy":np.__version__,"torch":torch.__version__,
        "generated_only":True,"epochs":EPOCHS,"steps":STEPS,"views_per_epoch":VIEWS,
        "views_per_update":BATCH,"optimizer_learning_rates":OPTIMIZERS,"modes":list(MODELS),
        "optional_perturbation":{"shape":"whole_quartets_only","scale":1e-16}})


def verified(binding,zero):
    lock=json.loads(LOCK.read_bytes())
    assert lock["source_deps_sha256"]==DEPS and lock["runner_sha256"]==digest(Path(__file__))
    assert lock["protocol_sha256"]==digest(ROOT/"protocol.json")
    assert lock["numpy"]==np.__version__ and lock["torch"]==torch.__version__
    return source(binding,zero),lock


def schedules(seed,y):
    records={mode:[] for mode in MODELS}
    quartet_rng=torch.Generator().manual_seed(seed+40000)
    row_rng=torch.Generator().manual_seed(seed+50000)
    classes=y.reshape(-1)
    for _ in range(EPOCHS):
        group_order=torch.randperm(GROUPS,generator=quartet_rng)
        quads=(4*group_order[:,None]+torch.arange(4)).flatten()
        rows=torch.randperm(VIEWS,generator=row_rng)
        positive=rows[classes[rows]==1].reshape(-1,BATCH//2)
        negative=rows[classes[rows]==-1].reshape(-1,BATCH//2)
        ranks=torch.empty_like(rows)
        ranks[rows]=torch.arange(VIEWS)
        class_balanced=torch.cat((positive,negative),dim=1)
        class_balanced=torch.gather(class_balanced,dim=1,index=ranks[class_balanced].argsort(dim=1))
        for mode,values in zip(MODELS,(quads.reshape(-1,BATCH),class_balanced,rows.reshape(-1,BATCH)),strict=True):
            assert torch.equal(torch.sort(values.flatten()).values,torch.arange(VIEWS))
            if mode in MODELS[:2]:
                assert torch.equal(classes[values].sum(-1),torch.zeros(4,dtype=classes.dtype))
            if mode=="whole_quartets":
                structured=values.reshape(4,-1,4)
                assert torch.equal(structured%4,torch.arange(4).expand_as(structured))
                assert torch.equal(structured//4,structured[:,:,:1].expand_as(structured)//4)
            records[mode].append(values)
    built={mode:torch.cat(values) for mode,values in records.items()}
    assert all(rows.shape==(STEPS,BATCH) for rows in built.values())
    return built


def safe_fraction(number):
    return str(number.numerator)+"/"+str(number.denominator)


def exact_moment(x,y):
    signed=[]
    for column in range(x.shape[-1]):
        values=x[...,column].flatten().tolist()
        labels=y.flatten().tolist()
        moment=sum((Fraction.from_float(v)*int(l) for l,v in zip(labels,values,strict=True)),Fraction())
        signed.append(moment)
    return signed


def max_difference(grads,reference):
    return max(float((a-b).abs().max()) for a,b in zip(grads,reference,strict=True))


def analytical_zero(w,v,moment):
    assert torch.count_nonzero(w)==0
    reads=[Fraction.from_float(value) for value in v.detach().tolist()]
    return (torch.tensor([[float(-read*s/(4*BATCH)) for s in moment] for read in reads],dtype=torch.float64),
            torch.zeros_like(v))


def probe(prior,grouped,train,schedule,seed):
    W,V=prior["start"](seed,"random",0.)
    x=train[0].reshape(VIEWS,-1)[schedule[0]].reshape(-1,4,W.shape[-1])
    y=train[1].flatten()[schedule[0]].reshape(-1,4)
    moment=exact_moment(x,y)
    oracle=analytical_zero(W,V,moment)
    grads=grouped(x,y,W,V)
    stock=torch.autograd.grad(F.softplus(-prior["scores"](x,W,V)*y).mean(),(W,V))
    flipped=grouped(x.reshape(BATCH,-1).flip(0).reshape_as(x),y.flatten().flip(0).reshape_as(y),W,V)
    assert tuple(exact_moment(x.reshape(BATCH,-1).flip(0),y.flatten().flip(0)))==tuple(moment)
    assert max_difference(grads,oracle)<1.e-13 and max_difference(grads,stock)<1.e-13 and max_difference(grads,flipped)<1.e-13
    return {"positive_count":int((y>0).sum()),"negative_count":int((y<0).sum()),
        "exact_signed_moment":[safe_fraction(n) for n in moment],
        "signed_linear_moment_l2":sqrt(sum(float(x)**2 for x in moment)),
        "signed_factor_moment":list(map(float,moment[:2])),
        "signed_nuisance_moment_l2":sqrt(sum(float(x)**2 for x in moment[2:])),
        "analytical_zero_input_gradient_l2":float(oracle[0].norm()),
        "actual_grouped_input_gradient_l2":float(grads[0].norm()),
        "actual_grouped_readout_gradient_l2":float(grads[1].norm()),
        "actual_stock_input_gradient_l2":float(stock[0].norm()),
        "grouped_minus_mathematical_gradient_max_abs":max_difference(grads,oracle),
        "stock_minus_mathematical_gradient_max_abs":max_difference(stock,oracle),
        "grouped_reverse_order_gradient_max_abs_change":max_difference(grads,flipped),
        "exact_moment_nonzero":any(moment)}


def cutoff(prior,model,cohort):
    W,V=model
    inputs,y=cohort
    with torch.inference_mode():
        margins=prior["scores"](inputs,W,V)
        stats=prior["cohort_stats"](margins*y)
        a,b,c,d=(margins[:,i] for i in range(4))
        mu=((a+b)+(c+d))*.25
        mx=((a+b)-(c+d))*.25
        my=((a-b)+(c-d))*.25
        product_=((a-b)+(d-c))*.25
        u,w=inputs[:,:,0],inputs[:,:,1]
        restored=mu[:,None]+u*mx[:,None]+w*my[:,None]+u*w*product_[:,None]
        deviation=float((restored-margins).abs().max())
        assert deviation<=1.e-13*max(1.,float(margins.abs().max()))
        roundoff=32*torch.finfo(margins.dtype).eps*margins.abs().amax(1)
        return {**stats,
            "multiview_parity_positive":int((product_>0).sum()),
            "multiview_parity_sign_above_readout_roundoff":int((product_>roundoff).sum()),
            "multiview_parity_positive_but_within_readout_roundoff":int(((product_>0)&(product_<=roundoff)).sum()),
            "median_absolute_interaction":float(product_.abs().median()),
            "median_joint_main_and_constant_signal":float((mu.square()+mx.square()+my.square()).sqrt().median()),
            "maximum_fourier_reconstruction_error":deviation}


def fit_one(prior,grouped,train,ordinary,shift,schedule,seed,mode,optimizer,scale):
    W,V=prior["start"](seed,"random",scale)
    assert W.numel()+V.numel()==104 and torch.count_nonzero(V)==8
    params=[W,V]
    opt=torch.optim.SGD(params,lr=OPTIMIZERS[optimizer]) if optimizer=="SGD" else torch.optim.AdamW(params,lr=OPTIMIZERS[optimizer],weight_decay=0.)
    snapshots={}
    max_seen_gradient=0.
    ages={}
    X=train[0].reshape(VIEWS,-1)
    Y=train[1].flatten()
    for step in range(STEPS+1):
        if step in AGES:
            snapshots[step]={name:cutoff(prior,params,scope) for name,scope in
                             (("fit",train),("ordinary",ordinary),("shift",shift))}
            ages[step]=float(W.detach().norm())
        if step<STEPS:
            sub=schedule[step]
            opt.zero_grad(set_to_none=True)
            W.grad,V.grad=grouped(X[sub].reshape(-1,4,W.shape[-1]),Y[sub].reshape(-1,4),W,V)
            max_seen_gradient=max(max_seen_gradient,float(W.grad.abs().max()),float(V.grad.abs().max()))
            opt.step()
    return {"seed":seed,"mode":mode,"optimizer":optimizer,"scale":scale,
            "curves":snapshots,"input_weight_norm_by_age":ages,"largest_gradient_seen":max_seen_gradient}


def summary(rows):
    result={}
    for mode in (*MODELS,"whole_quartets_tiny_perturbation"):
        chosen=[row for row in rows if (row["mode"] if row["scale"]==0 else "whole_quartets_tiny_perturbation")==mode]
        endpoints={}
        for label in ("ordinary","shift"):
            subset=[row["curves"][STEPS][label] for row in chosen]
            endpoints[label]={name:[r[name] for r in subset] for name in
                ("complete","multiview_parity_positive","multiview_parity_sign_above_readout_roundoff","loss")}
            for name in ("complete","multiview_parity_positive","multiview_parity_sign_above_readout_roundoff"):
                endpoints[label][name+"_total"]=sum(endpoints[label][name])
                endpoints[label][name+"_median_of_64"]=median(endpoints[label][name])
        result[mode]=endpoints
    return result


def experiment(binding,zero,out):
    (prior,exact),lock=verified(binding,zero)
    grouped=exact["grouped_gradients"]
    probes,rows,max_parity=[],[],0.
    schedule_evidence={}
    for seed in lock["seeds"]:
        train=prior["gen"](seed+10000,48,.65)
        ordinary=prior["gen"](seed+20000,64,.65)
        shift=prior["gen"](seed+30000,64,2.)
        for x,y in (train,ordinary,shift):
            assert not any(exact_moment(x,y))
            assert prior["cohort_stats"](x[:,:,0]*x[:,:,1]*y)["complete"]==len(y)
        batches=schedules(seed,train[1])
        schedule_evidence[str(seed)]={}
        for name,plan in batches.items():
            x=train[0].reshape(VIEWS,-1)[plan[0]].reshape(-1,4,prior["FEATURES"])
            y=train[1].flatten()[plan[0]].reshape(-1,4)
            W,V=prior["start"](seed,"random",.01)
            expected=torch.autograd.grad(F.softplus(-prior["scores"](x,W,V)*y).mean(),(W,V))
            parity=max_difference(grouped(x,y,W,V),expected)
            max_parity=max(max_parity,parity)
            assert parity<1.e-13
            probes.append({"seed":seed,"mode":name,**probe(prior,grouped,train,plan,seed)})
            labels=train[1].flatten()[plan]
            schedule_evidence[str(seed)][name]={
                "unbalanced_class_steps":int((labels.sum(-1)!=0).sum()),
                "input_index_schedule_sha256":sha256(json.dumps(plan.tolist(),separators=(",",":")).encode("ascii")).hexdigest(),
                "epochs_with_identical_complete_dataset_multiset":EPOCHS}
            for opt in OPTIMIZERS:
                rows.append(fit_one(prior,grouped,train,ordinary,shift,plan,seed,name,opt,0.))
                if name=="whole_quartets":
                    rows.append(fit_one(prior,grouped,train,ordinary,shift,plan,seed,name,opt,1e-16))
    controls=[r for r in rows if r["mode"]=="whole_quartets" and r["scale"]==0]
    assert len(controls)==2*len(lock["seeds"])
    assert all(r["largest_gradient_seen"]==0 and all(v==0 for v in r["input_weight_norm_by_age"].values())
           and all(p["complete"]==p["multiview_parity_positive"]==0 for age in r["curves"].values() for p in age.values())
           for r in controls)
    assert all((not item["exact_moment_nonzero"] and item["actual_grouped_input_gradient_l2"]==0)
               for item in probes if item["mode"]=="whole_quartets")
    result={"protocol":lock["protocol"],"lock_sha256":digest(LOCK),"generated_only":True,
        "nonzero_manual_autograd_max_absolute_discrepancy":max_parity,"exact_zero_whole_quartet_controls_all_pass":True,
        "first_step":probes,"schedule_evidence":schedule_evidence,"learning_cells":rows,
        "by_optimizer":{opt:summary([row for row in rows if row["optimizer"]==opt]) for opt in OPTIMIZERS}}
    write(out,result)


def main():
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","run"))
    parser.add_argument("--binding",type=Path,required=True)
    parser.add_argument("--zero",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=ROOT/"aggregate.json")
    a=parser.parse_args()
    torch.set_num_threads(1)
    if a.stage=="freeze":
        freeze(a.binding,a.zero)
    else:
        experiment(a.binding,a.zero,a.output)


if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Compare local predictive sensitivity and representation covariance on saved checkpoints."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from audit_kam_markov_support_dynamics import spectrum
from kam.data.markov_induction import episodes
from kam_learning_dynamics_markov import SEEDS,STATES,construct,hash_file
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read

PROTOCOL="kam-ld08-markov-predictive-fisher-v1"
ARMS=("T0","K1")
AGES=(0,64,256,1024)
WIDTHS=(64,128)
N=128
RANK=4
PROBE_SEED=572557
SCALES=(.01,.05)


def stable_softmax(z):
    e=np.exp(z-z.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def metrics(jacs,probabilities):
    n,k,_=jacs.shape
    assert probabilities.shape==(n,k)
    np.testing.assert_allclose(probabilities.sum(axis=-1),1.,atol=1e-12)
    centered=jacs-jacs.mean(axis=1,keepdims=True)
    result={"agop":np.einsum("nki,nkj->ij",jacs,jacs)/(n*k),
            "centered_agop":np.einsum("nki,nkj->ij",centered,centered)/(n*k)}
    average=(jacs*probabilities[:,:,None]).sum(axis=1,keepdims=True)
    shifts=jacs-average
    result["fisher"]=np.einsum("nk,nki,nkj->ij",probabilities,shifts,shifts)/n
    return result


def material(width):
    return {part:episodes(split=part,seed=PROBE_SEED,batch=width,rows=N,states=STATES,width=width,concentration=.5)
            for part in ("validation","test")}


def freeze(work,previous):
    reference=previous/"ld-markov-manifest.json"
    smoke=previous/"ld-markov-smoke.json"
    rejected=set(read(reference)["evaluation"]["validation_matrix_sha256"])
    locks={}
    for seed,arm in product(SEEDS,ARMS):
        name=f"{seed}-{arm}"
        f=previous/f"ld-markov-{name}.json"
        data=read(f)
        assert data["manifest_sha256"]==hash_file(reference)
        rejected.update(x for cell in data["test"].values() for x in cell["matrix_sha256"])
        locks[name]={"receipt_sha256":hash_file(f),
                     "snapshot":{str(p["step"]):p["snapshot_sha256"] for p in data["validation"] if p["step"] in AGES}}
    ids={f"{w}-{key}":list(panel.matrix_ids()) for w in WIDTHS for key,panel in material(w).items()}
    assert len(set(sum(ids.values(),[])+list(rejected)))==4*N+512
    write_json(work/"ld-fisher-manifest.json",{"protocol":PROTOCOL,"source_sha256":hash_file(Path(__file__)),
               "parent":{p.stem:hash_file(p) for p in (reference,smoke)},"locks":locks,"matrix_ids":ids,
               "widths":WIDTHS,"ages":AGES,"subspace_rank":RANK,"relative_amplitudes":SCALES})


def record(model, x, derivatives):
    holder=[]
    def detach(_b,_args,value):
        h=value.detach().requires_grad_(derivatives)
        holder.append(h)
        return h
    hook=model.blocks[0].register_forward_hook(detach)
    try:
        with torch.set_grad_enabled(derivatives):
            out=model(x)[:,-1]
        assert len(holder)==1
        h=holder[0]
        zs=out.detach().double().cpu().numpy()
        features=h.detach()[:,-1].double().cpu().numpy()
        if not derivatives:
            return zs,features,None
        all_grads=[]
        for label in range(STATES):
            gradient=torch.autograd.grad(out[:,label].sum(),h,retain_graph=label+1<STATES)[0]
            all_grads.append(gradient[:,-1].double().cpu().numpy())
        return zs,features,np.stack(all_grads,axis=1)
    finally:
        hook.remove()


def basis(g, descending=True):
    _,v=np.linalg.eigh(g)
    return v[:,-RANK:] if descending else v[:,:RANK]


def overlap(a,b):
    return float(np.square(a.T@b).sum()/RANK)


def perturbed(model,x,directions,epsilon,base):
    result=[]
    for delta in np.concatenate((directions.T,-directions.T),axis=0):
        step=torch.as_tensor(epsilon*delta,device=x.device,dtype=torch.float32)
        def edit(_b,_args,h):
            out=h.clone()
            out[:,-1]+=step
            return out
        hook=model.blocks[0].register_forward_hook(edit)
        try:
            with torch.no_grad():
                lips=model(x)[:,-1].double().log_softmax(-1).cpu().numpy()
        finally:
            hook.remove()
        result.append((np.exp(base)*(base-lips)).sum(-1))
    return np.mean(result,axis=0)


def run(work,previous,seed):
    manifest=work/"ld-fisher-manifest.json"
    spec=read(manifest)
    assert spec["source_sha256"]==hash_file(Path(__file__))
    for name,sha in spec["parent"].items():
        assert hash_file(previous/f"{name}.json")==sha
    ready=read(previous/"ld-markov-smoke.json")
    assert torch.cuda.get_device_name()==ready["gpu"] and str(torch.__version__)==ready["torch"]
    data={w:material(w) for w in WIDTHS}
    rng=np.random.default_rng(PROBE_SEED+seed)
    table={}
    device=torch.device("cuda")
    for arm,age,width in product(ARMS,AGES,WIDTHS):
        key=f"{seed}-{arm}"
        locked=spec["locks"][key]
        assert locked["receipt_sha256"]==hash_file(previous/f"ld-markov-{key}.json")
        path=previous/"snapshots"/key/f"{age}.pt"
        assert hash_file(path)==locked["snapshot"][str(age)]
        model=construct(seed,arm,device).eval().requires_grad_(False)
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
        arrays=data[width]
        assert all(list(p.matrix_ids())==spec["matrix_ids"][f"{width}-{kind}"] for kind,p in arrays.items())
        dev,test=(torch.as_tensor(arrays[kind].symbols[:,:-1],device=device) for kind in ("validation","test"))
        logits,h,jac=record(model,dev,True)
        held,z,_=record(model,test,False)
        direct=stable_softmax(held)
        prior=stable_softmax(logits)
        matrices=metrics(jac,prior)
        # A per-example common gradient added to all logits must not change predictive Fisher.
        common=rng.normal(size=(N,1,h.shape[1]))
        shifted=metrics(jac+common,prior)
        for t in ("centered_agop","fisher"):
            np.testing.assert_allclose(matrices[t],shifted[t],rtol=1e-10,atol=1e-12)
        hidden=h-h.mean(axis=0,keepdims=True)
        covariance=hidden.T@hidden/(N-1)
        spaces={name:basis(g) for name,g in matrices.items()}
        spaces["covariance"]=basis(covariance)
        spaces["fisher_bottom"]=basis(matrices["fisher"],descending=False)
        spaces["random"]=np.linalg.qr(rng.normal(size=(h.shape[-1],RANK)))[0]
        unit=float(np.median(np.linalg.norm(h,axis=1)))
        cells={}
        for name,u in spaces.items():
            response={}
            projected=float(np.trace(u.T@matrices["fisher"]@u)/RANK)
            for amplitude in SCALES:
                epsilon=unit*amplitude
                observed=perturbed(model,test,u,epsilon,np.log(direct))
                assert np.isfinite(observed).all() and observed.min()>=-1e-12
                response[str(amplitude)]={"native_kl":observed.tolist(),"fisher_prediction":.5*epsilon**2*projected}
            cells[name]={"alignment_with_fisher":overlap(spaces["fisher"],u),
                         "projected_information":projected,"outcomes":response}
        table.setdefault(arm,{}).setdefault(str(age),{})[str(width)]={
            "directions":cells,"dev_hidden":spectrum(h),"test_hidden":spectrum(z),"unit_hidden_norm":unit,
            "matrix_trace":{name:float(np.trace(g)) for name,g in matrices.items()}}
    write_json(work/f"ld-fisher-{seed}.json",{"protocol":PROTOCOL,"source_sha256":spec["source_sha256"],
               "manifest_sha256":hash_file(manifest),"seed":seed,"trace":table})


def summarize(work,output):
    manifest=work/"ld-fisher-manifest.json"
    spec=read(manifest)
    assert spec["source_sha256"]==hash_file(Path(__file__)) and spec["protocol"]==PROTOCOL
    raw={manifest.stem:hash_file(manifest)}
    runs=[]
    for seed in SEEDS:
        path=work/f"ld-fisher-{seed}.json"
        rec=read(path)
        assert rec["seed"]==seed and rec["manifest_sha256"]==hash_file(manifest)
        assert rec["source_sha256"]==spec["source_sha256"] and rec["protocol"]==PROTOCOL
        runs.append(rec["trace"])
        raw[path.stem]=hash_file(path)
    draws=np.random.default_rng(PROBE_SEED).integers(N,size=(10000,N))
    results={}
    for arm,age,width in product(ARMS,map(str,AGES),map(str,WIDTHS)):
        rows=[r[arm][age][width] for r in runs]
        directions={}
        for d in rows[0]["directions"]:
            selected=[r["directions"][d] for r in rows]
            out={}
            for a in map(str,SCALES):
                v=np.stack([p["outcomes"][a]["native_kl"] for p in selected])
                out[a]={"mean_kl":float(v.mean()),"paired_test95":np.quantile(v.mean(axis=0)[draws].mean(axis=1),(.025,.975)).tolist(),
                        "predicted_dev_mean_kl":float(np.mean([p["outcomes"][a]["fisher_prediction"] for p in selected]))}
            directions[d]={"outcomes":out,"align_fisher_by_seed":[r["alignment_with_fisher"] for r in selected]}
        p, q = (np.mean([r["directions"][m]["outcomes"]["0.01"]["native_kl"] for r in rows],axis=0)
                for m in ("fisher","covariance"))
        assert (q[draws].mean(axis=1)>0).all()
        relative=p[draws].mean(axis=1)/q[draws].mean(axis=1)
        results.setdefault(arm,{}).setdefault(age,{})[width]={
            "directions":directions,"fisher_covariance_ratio":float(p.mean()/q.mean()),
            "fisher_covariance_ratio95":np.quantile(relative,(.025,.975)).tolist()}
    v=results["K1"]["1024"]["64"]
    passed=v["fisher_covariance_ratio"]>=1.25 and v["fisher_covariance_ratio95"][0]>1
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"primary_gate":passed,"results":results})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","run","summary"))
    p.add_argument("work",type=Path)
    p.add_argument("other",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.phase=="freeze":
        freeze(a.work,a.other)
    elif a.phase=="run":
        assert a.seed in SEEDS
        torch.set_float32_matmul_precision("highest")
        run(a.work,a.other,a.seed)
    else:
        summarize(a.work,a.other)

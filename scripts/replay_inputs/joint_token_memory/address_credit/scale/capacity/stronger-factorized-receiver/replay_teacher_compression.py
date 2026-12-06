"""Fit archived Euclidean and probability-weighted teacher residual bases."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import archived
from fit_stronger import read, sha, write
from stronger_receiver import native_states

RANKS=(8,32,128)
BATCH=4
TRAIN_WINDOWS=512
DEV_WINDOWS=128


def metric_factor(weight, mean):
    """Return L such that eᵀ G e is ||Lᵀ e||² for column state error e."""
    center = mean @ weight
    shifted = weight-center[None,:]
    gram = shifted.T @ (mean[:,None]*shifted)
    ridge = .001*gram.diag().mean()
    assert bool(ridge>0)
    stable = (gram+gram.T)*.5+ridge*torch.eye(gram.size(0),device=gram.device)
    return torch.linalg.cholesky(stable),ridge


def make_bases(cov, factor):
    euclid = torch.linalg.eigh(cov).eigenvectors[:, -max(RANKS):].flip((1,))
    change = factor.T@cov@factor
    weighted = torch.linalg.eigh((change+change.T)*.5).eigenvectors[:, -max(RANKS):].flip((1,))
    return euclid,weighted


def project(delta, basis, rank, factor=None):
    q=basis[:, :rank]
    if factor is None:
        return (delta@q)@q.T
    transformed=((delta@factor)@q)@q.T
    return torch.linalg.solve_triangular(factor.T,transformed.T,upper=True).T


@torch.inference_mode()
def run(root, prior):
    receipt=root/"CHECKPOINT_VERIFIED.json"
    fixed=read(receipt)
    assert all(sha(root/"checkpoint"/name)==stamp for name,stamp in fixed["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    train, bank, tr=archived(root,prior,"train",fixed)
    val, vb, vr=archived(root,prior,"validation",fixed)
    train=train[np.random.default_rng(912363).permutation(len(train))[:TRAIN_WINDOWS]]
    val=val[np.random.default_rng(631633).permutation(len(val))[:DEV_WINDOWS]]
    n=bank.size(1)
    assert n==vb.size(1)==128
    d=model.config.hidden_size
    vocab=model.config.vocab_size
    cov=torch.zeros((d,d),device="cuda")
    p=torch.zeros(vocab,device="cuda",dtype=torch.float64)
    for i in range(0,len(train),BATCH):
        x=train[i:i+BATCH]
        short=native_states(model,x,256,n)
        full=native_states(model,x,x.size(1)-1,n)
        delta=(full.float()-short.float()).flatten(0,1)
        cov.addmm_(delta.T,delta)
        p += model.lm_head(short).float().softmax(-1).sum(dim=(0,1),dtype=torch.float64)
    p = (p/p.sum()).float()
    w=model.lm_head.weight.detach().float()
    f,ridge = metric_factor(w,p)
    euclid,weighted=make_bases(cov/(len(train)*n),f)
    totals={k:0. for k in ("short","full",*(f"{name}/{rank}" for name in ("euclidean","weighted")
                                              for rank in RANKS))}
    errors={key:0. for key in totals if "/" in key}
    physical={key:0. for key in errors}
    delta_energy=0.
    weighted_energy=0.
    window_rows=[]
    for i in range(0,len(val),BATCH):
        x=val[i:i+BATCH]
        short=native_states(model,x,256,n)
        full=native_states(model,x,x.size(1)-1,n)
        y=x[:,-n:]
        delta=full.float()-short.float()
        flat=delta.flatten(0,1)
        if i==0:
            unit=torch.eye(d,device=flat.device)
            for scale in (None,f):
                torch.testing.assert_close(project(flat[:8],unit,d,scale),flat[:8],
                                           atol=2e-4,rtol=1e-4)
        delta_energy+=float(flat.square().double().sum())
        weighted_energy+=float((flat@f).square().double().sum())
        cases={"short":short,"full":full}
        for name,basis,factor in (("euclidean",euclid,None),("weighted",weighted,f)):
            for rank in RANKS:
                key=f"{name}/{rank}"
                approx=project(flat,basis,rank,factor)
                res=flat-approx
                physical[key]+=float(res.square().double().sum())
                errors[key]+=float((res@f).square().double().sum())
                cases[key]=(short.float()+approx.reshape_as(delta)).to(short.dtype)
        group={}
        for name,state in cases.items():
            lp=model.lm_head(state).float().log_softmax(-1)
            loss=-lp.gather(-1,y[...,None]).squeeze(-1).double().sum(-1)
            totals[name]+=float(loss.sum())
            group[name]=loss.cpu().tolist()
        window_rows.extend(dict(zip(cases,cell,strict=True)) for cell in zip(*group.values(),strict=True))
    count=len(val)*n
    means={k:v/count for k,v in totals.items()}
    result=dict(source="archival-validation",train_targets=len(train)*n,validation_targets=count,
                rank_counts=RANKS,dose="oracle-full-minus-short",means=means,
                recovered_nll_fraction={k:(means["short"]-means[k])/(means["short"]-means["full"])
                                        for k in errors},
                energy_fraction={k:1-v/delta_energy for k,v in physical.items()},
                weighted_energy_fraction={k:1-v/weighted_energy for k,v in errors.items()},
                window_nll=window_rows,ridge=float(ridge),train=tr,validation=vr,model=sha(receipt),
                code=sha(Path(__file__)),protocol=sha(root/"STRONGER_TEACHER_COMPRESSION.md"))
    write(root/"STRONGER_TEACHER_COMPRESSION.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    run(a.root,a.prior)

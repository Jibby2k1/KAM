"""Audit whether the learned adapter output spans transmit a causal context oracle."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import ARMS, BATCH, PASSES, SEEDS, archived
from fit_stronger import read, sha, write
from stronger_receiver import native_states

CASES=("short","full","projected","complement","random_matched","shuffled_matched")


def projection(value,basis):
    return (value @ basis) @ basis.T


def scale_to(vector, norm):
    length=vector.norm(dim=-1,keepdim=True)
    assert bool(((length>0)|(norm==0)).all())
    return vector*(norm/length.clamp_min(1e-20))


def derangement(groups):
    """Map each fixed validation window to a different host."""
    order=np.argsort(groups,kind="stable")
    _,count=np.unique(groups,return_counts=True)
    offset=int(count.max())
    assert offset*2<=len(order)
    swap=np.empty(len(order),dtype=np.int64)
    swap[order]=np.roll(order,offset)
    assert not (groups==groups[swap]).any()
    return swap


@torch.inference_mode()
def run(root,prior,seed):
    checkpoint=root/"CHECKPOINT_VERIFIED.json"
    frozen=read(checkpoint)
    assert all(sha(root/"checkpoint"/key)==digest for key,digest in frozen["files"].items())
    folder=root/"joint"/str(seed)
    fitpath=folder/"receipt.json"
    receipt=read(fitpath)
    assert receipt["checkpoint"]==sha(checkpoint) and receipt["seed"]==seed
    assert receipt["history"][-1]["epoch"]==PASSES
    x,bank,check=archived(root,prior,"validation",frozen)
    assert tuple(receipt["validation"])==check
    selected=np.random.default_rng(631633).permutation(len(x))[:128]
    with np.load(prior/"tape"/"validation.npz",allow_pickle=False) as raw:
        groups=raw["hosts"][selected]
    swap=derangement(groups)
    x,bank=x[selected],bank[selected]
    n=bank.size(1)
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    short=[]
    full=[]
    for i in range(0,len(x),BATCH):
        text=x[i:i+BATCH]
        short.append(native_states(model,text,256,n))
        full.append(native_states(model,text,text.size(1)-1,n))
    low=torch.cat(short)
    high=torch.cat(full)
    delta=high.float()-low.float()
    y=x[:, -n:]
    width=model.config.hidden_size
    bases={}
    for arm in ARMS:
        f=folder/f"{arm}-{PASSES}.pt"
        assert sha(f)==receipt["history"][-1]["weights"][arm]
        params=torch.load(f,map_location="cpu",weights_only=True)
        matrix=params["up.weight"].double().numpy()
        assert matrix.shape==(width,32)
        q,s,_=np.linalg.svd(matrix,full_matrices=False)
        assert s[-1]>1e-12
        bases[arm]=torch.as_tensor(q,device="cuda",dtype=torch.float32)
    rng=np.random.default_rng(seed+71866)
    random_basis=np.linalg.qr(rng.standard_normal((width,32)),mode="reduced")[0]
    random_basis=torch.as_tensor(random_basis,device="cuda",dtype=torch.float32)
    totals={arm:{case:0. for case in CASES} for arm in ARMS}
    reports={}
    group_scores={arm:[] for arm in ARMS}
    for arm,q in bases.items():
        span=projection(delta,q)
        opp=delta-span
        norm=span.norm(dim=-1,keepdim=True)
        false=scale_to(projection(delta[swap],q),norm)
        random=scale_to(projection(delta,random_basis),norm)
        for control in (false,random):
            torch.testing.assert_close(control.norm(dim=-1),norm.squeeze(-1),atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(span+opp,delta,atol=2e-6,rtol=2e-6)
        before=delta.square().sum(-1)
        inner=span.square().sum(-1)
        outer=opp.square().sum(-1)
        torch.testing.assert_close(inner+outer,before,atol=2e-5,rtol=3e-5)
        # Keep the exact full hidden endpoint and explicitly check the residual reconstruction.
        torch.testing.assert_close((low.float()+delta).to(high.dtype),high,atol=2e-5,rtol=0)
        for i in range(0,len(x),BATCH):
            sl=slice(i,i+BATCH)
            start=low[sl].float()
            changes=(low[sl],high[sl],(start+span[sl]).to(low.dtype),
                     (start+opp[sl]).to(low.dtype),(start+random[sl]).to(low.dtype),
                     (start+false[sl]).to(low.dtype))
            per_case=[]
            for case,states in zip(CASES, changes,strict=True):
                logp=model.lm_head(states).float().log_softmax(-1)
                loss=-logp.gather(-1,y[sl][...,None]).squeeze(-1).double().sum(-1)
                totals[arm][case]+=float(loss.sum())
                per_case.append(loss.cpu().numpy())
            group_scores[arm].extend(np.stack(per_case,axis=-1).tolist())
        reports[arm]=dict(energy_fraction=float(inner.double().sum()/before.double().sum()),
                          nll={k:v/(len(x)*n) for k,v in totals[arm].items()},
                          positions_with_nonzero_full_delta=int((before>0).sum()))
    target=root/"joint"/"teacher_span"
    target.mkdir(exist_ok=True)
    _,g=np.unique(groups,return_inverse=True)
    write(target/f"{seed}.json",dict(seed=seed,source="archival-validation",targets=len(x)*n,
          prior_receipt=sha(fitpath),protocol=sha(root/"STRONGER_TEACHER_SPAN.md"),
          code=sha(Path(__file__)),measures=reports,order=list(CASES),window_groups=g.tolist(),
          window_losses=group_scores))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.seed)

"""Compare synchronous and stale loss anchors at a fixed observation budget."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_stronger import read, sha, write
from nasa_block_feedback import DECAY, feedback
from nasa_block_restore import BLOCKS, N, order_policy
from nasa_budgeted_feedback import budgeted
from score_nasa_natural import nll, substitutions
from stronger_receiver import native_states
from trace_causal_order import batches


def paired(losses, *, stale=False, periodic=False):
    batch,steps,count=losses.shape
    anchor=count-1
    scores=torch.zeros((batch,count),dtype=losses.dtype,device=losses.device)
    visits=torch.zeros_like(scores)
    indices=[]
    previous=None
    contrast=[]
    for t in range(steps):
        action=anchor-scores.flip((-1,)).argmax(-1)
        if periodic and t%8==0:
            action=torch.full_like(action,anchor)
        indices.append(action)
        scheduled=torch.full_like(action,t%anchor)
        alternative=torch.where(action==anchor,scheduled,action)[:,None]
        current=losses[:,t,anchor]
        comparator=previous if stale and previous is not None else current
        other=losses[:,t].gather(-1,alternative).squeeze(-1)
        reward=comparator-other
        scores=DECAY*scores
        scores.scatter_add_(1,alternative,(1-DECAY)*reward[:,None])
        visits.scatter_add_(1,alternative,torch.ones_like(reward[:,None]))
        visits[:,anchor]+=1
        previous=current
        contrast.append(reward)
    trace=torch.stack(indices,dim=1)
    result=losses.gather(-1,trace[...,None]).squeeze(-1)
    return result,trace,visits,torch.stack(contrast,dim=1)


def fixture():
    x=torch.tensor([[[2.,1.,4.],[1.,4.,3.],[9.,6.,8.],[2.,4.,1.]]],dtype=torch.float64)
    out,ids,visits,delta=paired(x)
    shift=torch.tensor([2.,-0.5,10.,1.25],dtype=x.dtype)[None,:,None]
    other,ids_shifted,_,delta_shifted=paired(x+shift)
    torch.testing.assert_close(other,out+shift.squeeze(-1),rtol=0,atol=0)
    assert torch.equal(ids,ids_shifted)
    torch.testing.assert_close(delta,delta_shifted,rtol=0,atol=0)
    assert visits.sum().item()==2*x.size(1)
    edited=x.clone()
    edited[:,2,:]=torch.tensor([0.,500.,-800.])
    assert torch.equal(paired(edited)[1][:,:3],ids[:,:3])
    stale=paired(x,stale=True)[3]
    assert not torch.equal(delta,stale)


def batch_result(model,intact,donor):
    edges=np.linspace(0,intact.size(1)-257,BLOCKS+1,dtype=int)
    blocks=[slice(a,b) for a,b in zip(edges,edges[1:])]
    short=native_states(model,intact,256,N)
    gold=intact[:,-N:]
    short_loss=nll(model,short,gold)
    wrong=torch.cat((donor[:,:-257],intact[:,-257:]),dim=1)
    torch.testing.assert_close(native_states(model,wrong,256,N),short,atol=0,rtol=0)
    loss=[]
    for part in blocks:
        restored=wrong.clone()
        restored[:,part]=intact[:,part]
        loss.append(nll(model,native_states(model,restored,restored.size(1)-1,N),gold))
    losses=torch.stack(loss,dim=-1)
    lexical=order_policy(model,intact,short,blocks)["lexical"].argmax(-1)
    fields=dict(short=short_loss,recent=losses[...,-1],full_feedback=feedback(losses,BLOCKS-1)[0],
                lexical=losses.gather(-1,lexical[...,None]).squeeze(-1),
                one_probe=budgeted(losses,short_loss,add_probe=True)[0])
    for label,flags in (("anchor",{}),("delayed",dict(stale=True)),("periodic",dict(periodic=True))):
        outcome,ids,visits,contrast=paired(losses,**flags)
        assert (visits.sum(-1)==2*N).all()
        fields[label]=outcome
        fields[f"{label}_anchor"]=(ids==BLOCKS-1).double()
        fields[f"{label}_switch"]=(ids[:,1:]!=ids[:,:-1]).double()
        fields[f"{label}_coverage"]=(visits>0).sum(-1,keepdim=True).double()
        fields[f"{label}_contrast"]=contrast
        fields[f"{label}_contrast_sq"]=contrast.square()
        fields[f"{label}_first32"]=outcome[:,:32]
        fields[f"{label}_last96"]=outcome[:,32:]
    return fields


@torch.inference_mode()
def run(root,nasa,budget,out):
    cert=read(root/"CHECKPOINT_VERIFIED.json")
    source_path=nasa/"NASA_SOURCE.json"
    tape=nasa/"NASA_HELD.npz"
    previous=read(budget/"NASA_BUDGETED_FEEDBACK.json")
    source=read(source_path)
    assert previous["source"]==sha(source_path) and source["tape"]==sha(tape)
    assert source["tokenizer"]==cert["files"]["tokenizer.json"]
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    with np.load(tape,allow_pickle=False) as rows:
        text=torch.as_tensor(rows["tokens"].astype(np.int64),device="cuda")
        hosts=rows["hosts"]
    years=np.asarray([source["reports"][group]["published"][:4] for group in hosts])
    _,donors,groups=substitutions(hosts,years)
    assert groups==previous["groups"]
    output=defaultdict(lambda:defaultdict(float))
    for sl in batches(len(text)):
        row=batch_result(model,text[sl],text[donors[sl]])
        values=torch.stack([v.sum(-1) for v in row.values()],dim=-1).tolist()
        for host,totals in zip(hosts[sl],values,strict=True):
            output[host]["n"]+=N
            for key,v in zip(row,totals,strict=True):
                output[host][key]+=v
    controls=("short","recent","full_feedback","one_probe","lexical")
    for host,row in output.items():
        assert max(abs(row[k]-previous["reports"][host][k]) for k in controls)<1e-7
    write(out/"NASA_ANCHORED_FEEDBACK.json",dict(source=sha(source_path),groups=groups,
         baseline=sha(budget/"NASA_BUDGETED_FEEDBACK.json"),code=sha(Path(__file__)),
         protocol=sha(out/"NASA_ANCHORED_FEEDBACK.md"),reports=output))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("paths",type=Path,nargs="*")
    a=p.parse_args()
    fixture()
    if not a.fixture:
        if len(a.paths)!=4:
            p.error("checkpoint, natural held, restricted feedback, output paths required")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(*a.paths)

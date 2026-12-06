"""Replay one- and two-observation feedback without revealing the current target."""
from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_stronger import read, sha, write
from nasa_block_feedback import DECAY, feedback
from nasa_block_restore import BLOCKS, N, order_policy
from score_nasa_natural import nll, substitutions
from stronger_receiver import native_states
from trace_causal_order import batches

SEEDS=(41071,41081,41093,41113,41117)


def budgeted(losses, short, explore=None, *, add_probe=False):
    batch,targets,count=losses.shape
    device=losses.device
    state=torch.zeros((batch,count),dtype=losses.dtype,device=device)
    ids=torch.zeros((batch,targets),dtype=torch.long,device=device)
    visits=torch.zeros_like(state)
    for t in range(targets):
        action=count-1-state.flip((-1,)).argmax(-1)
        if explore is not None:
            mask,random_id=explore
            action=torch.where(mask[:,t],random_id[:,t],action)
        ids[:,t]=action
        state=DECAY*state
        observed=action[:,None]
        if add_probe:
            probe=torch.full_like(action,t%count)
            probe=torch.where(probe==action,(probe+1)%count,probe)
            observed=torch.stack((action,probe),dim=-1)
        # This observation enters the state only after this token's choice.
        gain=short[:,t,None]-losses[:,t].gather(-1,observed)
        state.scatter_add_(1,observed,(1-DECAY)*gain)
        visits.scatter_add_(1,observed,torch.ones_like(gain))
    return losses.gather(-1,ids[...,None]).squeeze(-1),ids,visits


def fixture():
    events=torch.tensor([[[1.,6.,2.],[8.,2.,3.],[7.,0.,4.]]])
    short=torch.full((1,3),5.)
    initial=budgeted(events,short,add_probe=True)[1]
    changed=events.clone()
    changed[:,2]=torch.tensor([-90.,80.,90.])
    assert torch.equal(budgeted(changed,short,add_probe=True)[1],initial)
    assert torch.equal(budgeted(events,short)[1][:,:1],torch.tensor([[2]]))
    assert (budgeted(events,short,add_probe=True)[2].sum()==6).item()
    assert (budgeted(events,short)[2].sum()==3).item()


def group_scores(model,intact,donor,random):
    edges=np.linspace(0,intact.size(1)-257,BLOCKS+1,dtype=int)
    blocks=[slice(a,b) for a,b in zip(edges,edges[1:])]
    short=native_states(model,intact,256,N)
    y=intact[:,-N:]
    cropped=nll(model,short,y)
    mixed=torch.cat((donor[:,:-257],intact[:,-257:]),dim=1)
    torch.testing.assert_close(native_states(model,mixed,256,N),short,atol=0,rtol=0)
    options=[]
    for part in blocks:
        repaired=mixed.clone()
        repaired[:,part]=intact[:,part]
        options.append(nll(model,native_states(model,repaired,repaired.size(1)-1,N),y))
    losses=torch.stack(options,dim=-1)
    overlap=order_policy(model,intact,short,blocks)["lexical"].argmax(-1)
    whole=feedback(losses,BLOCKS-1)[0]
    fields=dict(short=cropped,full_feedback=whole,recent=losses[...,-1],
          lexical=losses.gather(-1,overlap[...,None]).squeeze(-1),
          mean=losses.mean(-1),oracle=losses.min(-1).values)
    for label,policy in (("observed",budgeted(losses,cropped)),
                         ("one_probe",budgeted(losses,cropped,add_probe=True))):
        outcome,ids,visits=policy
        fields[label]=outcome
        fields[f"{label}_switch"]=(ids[:,1:]!=ids[:,:-1]).double()
        fields[f"{label}_actions"]=(visits>0).sum(-1,keepdim=True).double()
    explore=[]
    for seed,(mask,ids) in zip(SEEDS,random,strict=True):
        outcome,actions,visits=budgeted(losses,cropped,(mask,ids))
        fields[f"explore_{seed}"]=outcome
        fields[f"explore_{seed}_switch"]=(actions[:,1:]!=actions[:,:-1]).double()
        fields[f"explore_{seed}_actions"]=(visits>0).sum(-1,keepdim=True).double()
        explore.append(outcome)
    fields["explore"]=torch.stack(explore).mean(0)
    return fields


@torch.inference_mode()
def run(root,nasa,benchmark,out):
    tape=nasa/"NASA_HELD.npz"
    source=nasa/"NASA_SOURCE.json"
    past=read(benchmark/"NASA_BLOCK_FEEDBACK.json")
    metadata=read(source)
    assert metadata["tape"]==sha(tape) and past["source"]==sha(source)
    cert=read(root/"CHECKPOINT_VERIFIED.json")
    assert cert["files"]["tokenizer.json"]==metadata["tokenizer"]
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    with np.load(tape,allow_pickle=False) as row:
        text=torch.as_tensor(row["tokens"].astype(np.int64),device="cuda")
        hosts=row["hosts"]
    years=np.asarray([metadata["reports"][h]["published"][:4] for h in hosts])
    _,donors,groups=substitutions(hosts,years)
    assert groups==past["groups"]
    random=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        mask=torch.as_tensor(rng.random((len(text),N))<.10,device="cuda")
        index=torch.as_tensor(rng.integers(BLOCKS,size=(len(text),N)),device="cuda")
        random.append((mask,index))
    report=defaultdict(lambda:defaultdict(float))
    for sl in batches(len(text)):
        rows=group_scores(model,text[sl],text[donors[sl]],[(m[sl],i[sl]) for m,i in random])
        values=torch.stack([v.sum(-1) for v in rows.values()],dim=-1).tolist()
        for key,x in zip(hosts[sl],values,strict=True):
            report[key]["n"]+=N
            for field,value in zip(rows,x,strict=True):
                report[key][field]+=value
    aliases=dict(short="short",full_feedback="feedback_one",recent="recent_one",
                 lexical="lexical_one",mean="mean_one",oracle="oracle_one")
    for host,row in report.items():
        assert max(abs(row[a]-past["reports"][host][b]) for a,b in aliases.items())<1e-7
    write(out/"NASA_BUDGETED_FEEDBACK.json",dict(source=sha(source),groups=groups,
          baseline=sha(benchmark/"NASA_BLOCK_FEEDBACK.json"),protocol=sha(out/"NASA_BUDGETED_FEEDBACK.md"),
          code=sha(Path(__file__)),seeds=list(SEEDS),reports=report))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("paths",type=Path,nargs="*")
    a=p.parse_args()
    fixture()
    if not a.fixture:
        if len(a.paths)!=4:
            p.error("checkpoint, NASA reference, full feedback run and output directories required")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(*a.paths)

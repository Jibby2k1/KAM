"""Test a causal feedback selector against fixed recent blocks."""
from collections import defaultdict
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_stronger import read, sha, write
from nasa_block_restore import BLOCKS, N, PAIRS, order_policy, pick
from score_nasa_natural import nll, substitutions
from stronger_receiver import native_states
from trace_causal_order import batches

DECAY=2**(-1/8)


def feedback(losses,recent):
    """Make each assignment before its target loss is added to the state."""
    batch,count,actions=losses.shape
    past=torch.zeros((batch,actions),dtype=losses.dtype,device=losses.device)
    choice=torch.full((batch,),recent,device=losses.device,dtype=torch.long)
    all_ids=[]
    for t in range(count):
        all_ids.append(choice)
        raw=losses[:,t]
        past=DECAY*past+(1-DECAY)*(raw-raw.mean(-1,keepdim=True))
        choice=past.argmin(-1)
    ids=torch.stack(all_ids,dim=1)
    return losses.gather(-1,ids[...,None]).squeeze(-1),ids


def fixture():
    scores=torch.tensor([[[1.,8.],[6.,2.],[5.,3.]]])
    _,ids=feedback(scores,recent=1)
    assert ids.tolist()==[[1,0,0]]
    altered=scores.clone()
    altered[:,2]=torch.tensor([-400.,400.])
    assert torch.equal(feedback(altered,1)[1],ids)
    altered[:,1]=torch.tensor([600.,-200.])
    assert torch.equal(feedback(altered,1)[1][:,:2],ids[:,:2])


def data_for_batch(model,intact,donor):
    edges=np.linspace(0,intact.size(1)-257,BLOCKS+1,dtype=int)
    blocks=[slice(a,b) for a,b in zip(edges,edges[1:])]
    short=native_states(model,intact,256,N)
    edited=torch.cat((donor[:,:-257],intact[:,-257:]),dim=1)
    torch.testing.assert_close(native_states(model,edited,256,N),short,atol=0,rtol=0)
    y=intact[:,-N:]

    def score(x):
        return nll(model,native_states(model,x,x.size(1)-1,N),y)

    def restoration(subset):
        x=edited.clone()
        for i in subset:
            x[:,blocks[i]]=intact[:,blocks[i]]
        return score(x)

    one=torch.stack([restoration((i,)) for i in range(BLOCKS)],dim=-1)
    two=torch.stack([restoration(group) for group in PAIRS],dim=-1)
    original=score(intact)
    wrong=score(edited)
    policies=order_policy(model,intact,short,blocks)
    fields=dict(short=nll(model,short,y),intact=original,wrong=wrong)
    for name,scores in policies.items():
        fields[f"{name}_one"],fields[f"{name}_two"],_=pick(one,two,scores)
    for name,tensor,most_recent in (("one",one,BLOCKS-1),("two",two,len(PAIRS)-1)):
        fixed=tensor[...,most_recent]
        scores,ids=feedback(tensor,most_recent)
        changes=(ids[:,1:]!=ids[:,:-1]).double()
        fields.update({
            f"mean_{name}":tensor.mean(-1),
            f"oracle_{name}":tensor.min(-1).values,
            f"recent_{name}":fixed,
            f"feedback_{name}":scores,
            f"switch_{name}":changes,
            f"first32_recent_{name}":fixed[:,:32],
            f"last96_recent_{name}":fixed[:,32:],
            f"first32_feedback_{name}":scores[:,:32],
            f"last96_feedback_{name}":scores[:,32:],
        })
    return fields


@torch.inference_mode()
def run(root,nasa,restore,out):
    source=nasa/"NASA_SOURCE.json"
    tape=nasa/"NASA_HELD.npz"
    base=read(nasa/"NASA_NATURAL_RESULTS.json")
    previous=read(restore/"NASA_BLOCK_RESTORE.json")
    source_receipt=read(source)
    assert previous["source"]==base["source"]==sha(source) and source_receipt["tape"]==sha(tape)
    cert=read(root/"CHECKPOINT_VERIFIED.json")
    assert source_receipt["tokenizer"]==cert["files"]["tokenizer.json"]
    assert all(sha(root/"checkpoint"/k)==digest for k,digest in cert["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    with np.load(tape,allow_pickle=False) as data:
        text=torch.as_tensor(data["tokens"].astype(np.int64),device="cuda")
        hosts=data["hosts"]
    years=np.asarray([source_receipt["reports"][h]["published"][:4] for h in hosts])
    _,donor,groups=substitutions(hosts,years)
    assert groups==previous["groups"]==base["donor_components"]
    totals=defaultdict(lambda:defaultdict(float))
    for sl in batches(len(text)):
        rows=data_for_batch(model,text[sl],text[donor[sl]])
        matrix=torch.stack([v.double().sum(-1) for v in rows.values()],dim=-1).tolist()
        for host,metrics in zip(hosts[sl],matrix,strict=True):
            totals[host]["n"]+=N
            for metric,value in zip(rows,metrics,strict=True):
                totals[host][metric]+=value
    reference=("short","intact","wrong",*(f"{k}_{b}" for k in ("mean","oracle","lexical","dot")
                  for b in ("one","two")))
    for host,row in totals.items():
        assert max(abs(row[k]-previous["reports"][host][k]) for k in reference)<1e-7
        assert abs(row["recent_one"]-previous["reports"][host]["restore_block_5"])<1e-7
    write(out/"NASA_BLOCK_FEEDBACK.json",dict(source=sha(source),groups=groups,
          restoration=sha(restore/"NASA_BLOCK_RESTORE.json"),protocol=sha(out/"NASA_BLOCK_FEEDBACK.md"),
          code=sha(Path(__file__)),reports=totals))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("paths",type=Path,nargs="*")
    a=p.parse_args()
    fixture()
    if not a.fixture:
        if len(a.paths)!=4:
            p.error("checkpoint, natural study, restoration study and output directories required")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(*a.paths)

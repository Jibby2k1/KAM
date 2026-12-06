"""Measure native counterfactual dependence on six earlier report blocks."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_stronger import read, sha, write
from score_nasa_natural import nll, substitutions
from stronger_receiver import native_states
from trace_causal_order import batches

BLOCKS=6
N=128
PAIRS=tuple(combinations(range(BLOCKS),2))
PAIR_NAME={pair:k for k,pair in enumerate(PAIRS)}


def order_policy(model,intact,short,blocks):
    embed=model.get_input_embeddings()(intact[:,:-257]).float()
    means=torch.stack([embed[:,part].mean(1) for part in blocks],dim=1)
    dot=torch.nn.functional.normalize(short.float(),dim=-1)@(
        torch.nn.functional.normalize(means,dim=-1).transpose(1,2))
    first=intact.size(1)-N
    starts=torch.arange(first,intact.size(1),device=intact.device)[:,None]-torch.arange(
        32,0,-1,device=intact.device)[None,:]
    words=intact[:,starts]
    history=intact[:,:-257]
    counts=(words[...,None]==history[:,None,None,:]).sum(-1).clamp_min(1)
    lexical=[]
    for part in blocks:
        hits=(words[...,None]==history[:,None,None,part]).any(-1)
        lexical.append((hits/counts).sum(-1))
    return {"lexical":torch.stack(lexical,dim=-1),"dot":dot}


def pick(loss_1,loss_2,salience):
    ids=salience.argsort(dim=-1,descending=True,stable=True)
    best_one=loss_1.gather(-1,ids[...,:1]).squeeze(-1)
    selected=ids[...,:2].sort(dim=-1).values
    lookup=torch.full((BLOCKS,BLOCKS),-1,device=salience.device,dtype=torch.long)
    for pair,i in PAIR_NAME.items():
        lookup[pair]=i
    which=lookup[selected[...,0],selected[...,1]]
    assert (which>=0).all()
    best_two=loss_2.gather(-1,which[...,None]).squeeze(-1)
    return best_one,best_two,which


def fixture():
    one=torch.arange(6,dtype=torch.float)[None,None]
    two=torch.arange(15,dtype=torch.float)[None,None]
    salience=torch.tensor([[[0.,5.,0.,0.,0.,2.]]])
    v1,v2,index=pick(one,two,salience)
    assert v1.item()==1 and v2.item()==index.item()==PAIR_NAME[1,5]


def data_for_batch(model,intact,donor):
    offsets=np.linspace(0,intact.size(1)-257,BLOCKS+1,dtype=int)
    blocks=[slice(a,b) for a,b in zip(offsets,offsets[1:])]
    short=native_states(model,intact,256,N)
    edited=torch.cat((donor[:,:-257],intact[:,-257:]),dim=1)
    assert torch.equal(edited[:,-257:],intact[:,-257:])
    torch.testing.assert_close(native_states(model,edited,256,N),short,atol=0,rtol=0)
    y=intact[:,-N:]

    def score(text):
        return nll(model,native_states(model,text,text.size(1)-1,N),y)

    def restore(group):
        x=edited.clone()
        for i in group:
            part=blocks[i]
            x[:,part]=intact[:,part]
        return score(x)

    original=score(intact)
    wrong=score(edited)
    one=torch.stack([restore((i,)) for i in range(BLOCKS)],dim=-1)
    two=torch.stack([restore(i) for i in PAIRS],dim=-1)
    fields={"short":nll(model,short,y),"intact":original,"wrong":wrong,
            "mean_one":one.mean(-1),"mean_two":two.mean(-1),
            "oracle_one":one.min(-1).values,"oracle_two":two.min(-1).values,
            "oracle_one_or_none":torch.minimum(wrong,one.min(-1).values),
            "oracle_two_or_none":torch.minimum(wrong,two.min(-1).values),
            **{f"restore_block_{i}":one[...,i] for i in range(BLOCKS)}}
    effects=torch.stack([one[...,i]+one[...,j]-two[...,k]-wrong
                         for (i,j),k in PAIR_NAME.items()],dim=-1)
    fields["mean_two_block_interaction"]=effects.mean(-1)
    for policy,weights in order_policy(model,intact,short,blocks).items():
        a,b,c=pick(one,two,weights)
        fields[f"{policy}_one"]=a
        fields[f"{policy}_two"]=b
        fields[f"{policy}_two_interaction"]=effects.gather(-1,c[...,None]).squeeze(-1)
    return fields


@torch.inference_mode()
def run(root,nasa,out):
    source=read(nasa/"NASA_SOURCE.json")
    tape=nasa/"NASA_HELD.npz"
    stable=read(nasa/"NASA_NATURAL_RESULTS.json")
    assert stable["source"]==sha(nasa/"NASA_SOURCE.json") and source["tape"]==sha(tape)
    pin=root/"CHECKPOINT_VERIFIED.json"
    cert=read(pin)
    assert cert["files"]["tokenizer.json"]==source["tokenizer"]
    assert all(sha(root/"checkpoint"/k)==digest for k,digest in cert["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    with np.load(tape,allow_pickle=False) as data:
        text=torch.as_tensor(data["tokens"].astype(np.int64),device="cuda")
        names=data["hosts"]
    year=np.asarray([source["reports"][name]["published"][:4] for name in names])
    _,mismatch,groups=substitutions(names,year)
    assert groups==stable["donor_components"]
    scores=defaultdict(lambda:defaultdict(float))
    for sl in batches(len(text)):
        fields=data_for_batch(model,text[sl],text[mismatch[sl]])
        block=torch.stack([v.sum(-1) for v in fields.values()],dim=-1).tolist()
        for name,row in zip(names[sl],block,strict=True):
            scores[name]["n"]+=N
            for label,value in zip(fields,row,strict=True):
                scores[name][label]+=value
    for previous,current in (("short","short"),("full/intact","intact"),("full/other","wrong")):
        assert max(abs(stable["reports"][name][previous]-row[current])
                   for name,row in scores.items())<1e-7
    write(out/"NASA_BLOCK_RESTORE.json",dict(source=stable["source"],groups=groups,
          archive=sha(nasa/"NASA_NATURAL_RESULTS.json"),protocol=sha(out/"NASA_BLOCK_RESTORE.md"),
          code=sha(Path(__file__)),reports=scores))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("paths",type=Path,nargs="*")
    a=p.parse_args()
    fixture()
    if not a.fixture:
        if len(a.paths)!=3:
            p.error("checkpoint, frozen NASA run and output directory are required")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(*a.paths)

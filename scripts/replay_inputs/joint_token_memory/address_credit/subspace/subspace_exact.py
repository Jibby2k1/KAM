"""Probe hard selector dependence on learned key subspaces."""
import argparse
from pathlib import Path

import numpy as np
import torch

from auxiliary.score_address import ARMS,STEP,checkpoint,signature_aux
from complement_model import Decoder
from prepare import TARGETS,WINDOW,sha_file
from shared_direction import directions
from train import SEEDS,inputs,read,write

DIMS=(1,2,4,8)
BANDS=("near","far")
COLUMNS=("positions","slot_overlap","exact","certified","opportunities","hits","ties","mean_error_numerator")


@torch.inference_mode()
def key_basis(model,raw):
    keys=[]
    for i in range(0,len(raw),4):
        _, k=directions(model,raw[i:i+4].long())
        keys.append(k[:,::16].double().reshape(-1,k.shape[-1]))
    b=torch.cat(keys)
    pos=b-b.mean(0,keepdim=True)
    cov=pos.T@pos
    eig,base=torch.linalg.eigh(cov)
    base=base.flip(1)
    fraction=eig.flip(0).cumsum(0)/eig.sum()
    return base,fraction


def collect(ref,out,keep,err,truth,lexmiss,k):
    masked=ref.masked_fill(~keep,-torch.inf)
    r0=masked.topk(k+1,dim=-1)
    # Match the original selector's k-call for its tie policy.
    # The k+1 call supplies score values only for the certificate.
    p=masked.topk(k,dim=-1).indices
    q=out.masked_fill(~keep,-torch.inf).topk(k,dim=-1).indices
    common=(p[...,None]==q[...,None,:]).any(-1).sum(-1)
    gap=r0.values[...,k-1]-r0.values[...,k]
    bound=err.abs().masked_fill(~keep,0.).amax(-1)
    certified=gap>2*bound
    exact=common==k
    assert torch.all(~certified|exact)
    opportunity=(truth&keep).any(-1)&lexmiss
    found=truth.gather(-1,q).any(-1)&opportunity
    return torch.stack((torch.ones_like(common),common,exact,certified,opportunity,found,gap==0,bound),-1).double()


@torch.inference_mode()
def evaluate(model,source,basis,random):
    raw,banks,groups=source
    out={}
    t=torch.arange(WINDOW-TARGETS,WINDOW)[None,:,None]
    pos=torch.arange(1,WINDOW-1)[None,None,:]
    bands=[((t>pos)&(t-pos<=128),16),(t-pos>128,8)]
    for i in range(0,len(raw),4):
        x,z=raw[i:i+4].long(),banks[i:i+4].long()
        q,k=directions(model,x)
        q,k=q.double(),k.double()
        full=torch.bmm(q,k.transpose(1,2))
        y=x[:,-TARGETS:,None]
        truth=x[:,None,1:-1]==y
        where,depth=z.unbind(-1)
        old=x.gather(1,where.flatten(1)).view_as(where)
        miss=~((old==y)&(depth>0)).any(-1)
        variants={"full":full}
        for kind,space in (("pca",basis),("random",random)):
            query=q@space
            key=k@space
            components=torch.bmm(query,key.transpose(1,2))
            torch.testing.assert_close(components,full,rtol=0,atol=2e-14)
            for r in DIMS:
                low=torch.bmm(query[...,:r],key[...,:r].transpose(1,2))
                variants[f"{kind}/keep/{r}"]=low
                variants[f"{kind}/remove/{r}"]=full-low
        for name,scores in variants.items():
            block=out.setdefault(name,{})
            for band,(mask,budget) in zip(BANDS,bands,strict=True):
                row=collect(full,scores,mask,full-scores,truth,miss,budget).sum(1).numpy()
                v=block.setdefault(band,{})
                for g,r in zip(groups[i:i+4],row,strict=True):
                    assert str(g) not in v
                    v[str(g)]=r.tolist()
    return out


def select(prior,role,seed):
    src=inputs(prior/"tape",prior/"bank",role,"cpu")
    take=np.random.default_rng(seed).permutation(len(src[0]))
    seen={}
    for i in take:
        seen.setdefault(str(src[2][i]),int(i))
        if len(seen)==32:
            break
    assert len(seen)==32
    order=list(seen.values())
    return tuple(x[order] for x in src)


def run(root,prior,seed,arm):
    lock=root/"auxiliary"/"SEALED.json"
    assert signature_aux(root,prior)==read(lock)
    cp=checkpoint(root,seed,arm)
    assert sha_file(cp)==read(lock)["fits"][f"{seed}-{arm}"]["checkpoint"]
    model=Decoder("dot",seed).eval()
    model.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True))
    dev=select(prior,"validation",721346)
    test=select(prior,"test",625001)
    assert not set(dev[2]).intersection(test[2])
    basis,eig=key_basis(model,dev[0])
    rng=torch.Generator().manual_seed(637731)
    random=torch.linalg.qr(torch.randn(basis.shape,dtype=torch.float64,generator=rng))[0]
    result=evaluate(model,test,basis,random)
    output=root/"geometry"/"subspace_exact"
    output.mkdir(exist_ok=True)
    write(output/f"{seed}-{arm}.json",dict(seed=seed,arm=arm,age=STEP,cols=COLUMNS,rows=result,
         eig_fraction=eig.tolist(),seal=sha_file(lock),protocol=sha_file(root/"geometry"/"SUBSPACE_EXACT.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("arm",choices=ARMS)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.seed,a.arm)

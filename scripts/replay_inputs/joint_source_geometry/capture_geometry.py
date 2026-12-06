"""Capture trained historical-prefix geometry on a previously opened tape."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from joint_source import HISTORY, Native, support_vectors
from joint_train import AGES, SEEDS, data
from native_model import choose_bank
from native_tape import SPAN, TARGETS, sha, write


def select(dataset):
    raw, bank, docs = dataset
    values, age, depths=choose_bank(raw.long(),bank.long(),"fixed")
    t=torch.arange(SPAN,SPAN+TARGETS)
    far=(age>128)&(age<=t[None,:,None]-HISTORY)&(depths>0)
    gold=values==raw[:,-TARGETS:].unsqueeze(-1)
    right=far&gold
    wrong=far&~gold
    candidates=(right.any(-1)&wrong.any(-1)).cpu().numpy()
    rng=np.random.default_rng(690313)
    doc=docs.cpu().numpy()
    chosen=[]
    for label in np.unique(doc):
        rows=np.flatnonzero((doc==label)&candidates.any(1))
        for row in rng.permutation(rows)[:8]:
            step=int(rng.choice(np.flatnonzero(candidates[row])))
            good=int(right[row,step].int().argmax())
            bad=int(wrong[row,step].int().argmax())
            chosen.append((int(row),step,good,bad,int(label)))
    assert len(chosen)>=64
    return np.array(chosen)


@torch.inference_mode()
def capture(net,dataset,chosen):
    batch,bank,_=dataset
    xs=[]
    ys=[]
    for group in np.array_split(chosen,max(1,len(chosen)//16)):
        row,step,good,bad,docs=group.T
        r=batch[row].long()
        b=bank[row].long()
        v,age,d=choose_bank(r,b,"fixed")
        _,src,valid=support_vectors(r,net.body.embed,age,d>0)
        i=torch.arange(len(r))
        pick=np.stack((good,bad),1)
        context=normalize(src[i[:,None],step[:,None],pick],dim=-1)
        value=v[i[:,None],step[:,None],pick]
        assert valid[i[:,None],step[:,None],pick].all()
        e=normalize(net.body.embed(value).float(),dim=-1)
        score=(context*e).sum(-1)
        xs.append(context.numpy())
        ys.append(np.stack((value.numpy(),score.numpy()),axis=-1))
    return np.concatenate(xs),np.concatenate(ys)


def geometry(x,y,docs,basis,center,shuffles):
    point=x.reshape(-1,x.shape[-1])
    scores=y[:,:,1]
    values=y[:,:,0].reshape(-1)
    labels=np.tile([1,0],len(docs))
    doc=np.repeat(docs,2)
    p=(point-center)@basis
    matched=(values[:,None]==values[None,:])&(doc[:,None]!=doc[None,:])
    good=matched.any(1)
    permutation=(labels[None,:]^np.repeat(shuffles,2,axis=1)).astype(bool)
    diagnostics={}
    for label,coordinates in (("full",point),("projection",p)):
        distance=((coordinates**2).sum(1)[:,None]+(coordinates**2).sum(1)[None,:]-2*coordinates@coordinates.T)
        neighbor=np.where(matched,distance,np.inf).argmin(1)[good]
        truth=(labels[good]==labels[neighbor]).mean()
        sims=(permutation[:,good]==permutation[:,neighbor]).mean(1)
        diagnostics[label]=dict(agreement=float(truth),null_interval=np.quantile(sims,[.025,.975]).tolist(),
                                targets=int(good.sum()))
    return dict(cosine_margin=float((scores[:,0]-scores[:,1]).mean()),
                margin_quantiles=np.quantile(scores[:,0]-scores[:,1],[.1,.5,.9]).tolist(),
                diagnostics=diagnostics,coordinates=p.reshape(-1,2,2).tolist())


def load(path):
    return json.loads(path.read_text())


def run(root,tape,seed):
    lock=load(root/"run"/"QUALIFIED.json")
    ds,digest=data(tape,"wiki",torch.device("cpu"))
    assert digest==lock["tests"]["wiki"]
    picked=select(ds)
    fit_path=root/"run"/f"fit-{seed}-source.json"
    fit=load(fit_path)
    assert sha(fit_path)==lock["fit"][fit_path.name]
    rows={}
    for age in AGES:
        ckpt=root/"run"/f"{seed}-source-{age}.pt"
        assert sha(ckpt)==fit["trace"][str(age)]["sha256"]
        m=Native("source",seed)
        m.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"))
        m.eval()
        x,y=capture(m,ds,picked)
        rows[str(age)]=(x,y,m.memory.source_weight.item())
    final=rows[str(AGES[-1])][0].reshape(-1,rows[str(AGES[-1])][0].shape[-1])
    center=final.mean(0)
    _,s,v=np.linalg.svd(final-center,full_matrices=False)
    shuffles=np.random.default_rng(567163).integers(0,2,(400,len(picked)),dtype=np.int8)
    summary={k:dict(source_weight=w,**geometry(x,y,picked[:,-1],v[:2].T,center,shuffles))
             for k,(x,y,w) in rows.items()}
    write(root/"run"/f"geometry-{seed}.json",dict(seed=seed,chosen_pairs=len(picked),
          documents=len(np.unique(picked[:,-1])),explained=float(np.square(s[:2]).sum()/np.square(s).sum()),
          seal=sha(root/"run"/"QUALIFIED.json"),checkpoints=summary))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("tape",type=Path)
    cli.add_argument("seed",type=int,choices=SEEDS)
    a=cli.parse_args()
    torch.set_num_threads(2)
    run(a.root,a.tape,a.seed)

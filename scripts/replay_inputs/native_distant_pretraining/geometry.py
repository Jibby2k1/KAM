"""Measure checkpoint drift and reliability on aligned, sealed validation rows."""
import argparse
from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from native_model import Native,choose_bank
from native_tape import TARGETS,sha,write
from native_train import SEEDS,AGES,data

MODES=("fixed","affine","product")
N=256
POS=(3,11,19,27)
LABELS=("unsupported","near only","far only","both")


def gather(net,dataset,chosen):
    device=next(net.parameters()).device
    raw_input,bank_input,groups=dataset
    arrays=[]
    doc=[]
    ids=torch.as_tensor(chosen,device=device)
    with torch.inference_mode():
        for part in ids.split(32):
            raw,bank=raw_input[part].long(),bank_input[part].long()
            doc.extend(np.repeat(groups[part].cpu().numpy(),len(POS)).tolist())
            with torch.autocast(device.type,enabled=device.type=="cuda",dtype=torch.bfloat16):
                x=raw[:,-129:-1]
                h=net.body.norm(net.body.blocks(net.body.embed(x)+net.body.positions[:x.shape[1]])[:,-TARGETS:])
                lp=F.linear(h,net.body.embed.weight).float().log_softmax(-1)
                val,age,depth=choose_bank(raw,bank,"fixed")
                weight,gate=net.memory(lp,val,age,depth)
                labels=raw[:,-TARGETS:]
                correct=(val==labels.unsqueeze(-1))&(depth>0)
                far=((age>128)&correct).any(-1)
                near=((age<=128)&correct).any(-1)
                category=near.long()+2*far.long()
                p=lp.gather(-1,labels.unsqueeze(-1)).squeeze(-1).exp()
                c=(correct*weight).sum(-1)
                features=torch.stack((lp.amax(-1).exp(),(weight*depth/8).sum(-1),
                             gate,c,p,(weight*(age>128)).sum(-1),category.float()),dim=-1)
            h=h[:,POS].reshape(-1,h.shape[-1]).float().cpu().numpy()
            f=features[:,POS].reshape(-1,features.shape[-1]).cpu().numpy()
            arrays.append((h,f))
    state,features=zip(*arrays,strict=True)
    return np.vstack(state).astype(float),np.vstack(features).astype(float),np.asarray(doc)


def center(x):
    return x - x.mean(0,keepdims=True)


def cka(x,y):
    x,y=center(x),center(y)
    return float(np.linalg.norm(x.T@y,"fro")**2 /
                 (np.linalg.norm(x.T@x,"fro")*np.linalg.norm(y.T@y,"fro")))


def nearest(x,k):
    square=(x*x).sum(axis=1)
    d=square[:,None]+square[None,:]-2*x@x.T
    np.fill_diagonal(d,np.inf)
    return np.argpartition(d,k-1,axis=1)[:,:k]


def neighborhood(x,visual,categories,docs):
    k=10
    nn=nearest(x,k)
    nn2=nearest(visual,k)
    same=lambda y:float(np.mean(y[:,None]==y[nn]))
    pooled=float(np.mean((nn[:,:,None]==nn2[:,None,:]).any(axis=2)))
    expected=k/(len(x)-1)
    rng=np.random.default_rng(561848)
    groups=[np.flatnonzero(docs==i) for i in np.unique(docs)]
    null=[]
    for _ in range(200):
        perm=categories.copy()
        for idx in groups:
            perm[idx]=rng.permutation(perm[idx])
        null.append(same(perm))
    return dict(label_neighbor_agreement=same(categories), within_document_sham=float(np.mean(null)),
                sham_q95=np.quantile(null,[.025,.975]).tolist(),projection_neighbor_recall=pooled,
                random_recall=expected)


def cells(f,bounds):
    conf_edge,depth_edge=bounds
    out=[]
    for i in range(len(conf_edge)-1):
        for j in range(len(depth_edge)-1):
            match=(f[:,0]>=conf_edge[i])&(f[:,0]<conf_edge[i+1])&(f[:,1]>=depth_edge[j])&(f[:,1]<depth_edge[j+1])
            a=f[match]
            if len(a):
                slope=1-a[:,3]/a[:,4]
                out.append(dict(confidence=i,depth=j,targets=len(a),gate=float(a[:,2].mean()),
                                far_weight=float(a[:,5].mean()),oracle_wants_more=float(np.mean(slope<0)),
                                median_zero_gate_derivative=float(np.median(slope))))
    return out


def analyze(tape,run,seed,out,device):
    ds,digest=data(tape,"validation",device)
    chosen=np.sort(np.random.default_rng(261205).choice(len(ds[0]),N,replace=False))
    states,features,groups={}, {},None
    for mode in MODES:
        receipt=json.loads((run/f"fit-{seed}-{mode}.json").read_text())
        assert receipt["tape"]==digest
        net=Native(mode,seed).to(device).eval()
        for age in AGES:
            path=run/f"{seed}-{mode}-{age}.pt"
            assert receipt["trace"][str(age)]["sha256"]==sha(path)
            net.load_state_dict(torch.load(path,map_location=device,weights_only=True))
            x,f,g=gather(net,ds,chosen)
            assert groups is None or np.array_equal(groups,g)
            states[mode,age],features[mode,age],groups=x,f,g
    ref=states["fixed",0]
    labels=features["fixed",0][:,-1].astype(int)
    assert all(np.array_equal(f[:,-1],labels) for f in features.values())
    for mode in MODES:
        assert np.array_equal(states[mode,0],ref)
    # A shared basis from final states permits direct within-seed comparisons.
    stack=np.vstack([states[m,AGES[-1]] for m in MODES])
    origin=stack.mean(0)
    _,values,axis=np.linalg.svd(stack-origin,full_matrices=False)
    basis=axis[:2].T
    rng=np.random.default_rng(230550)
    picked=np.sort(rng.choice(len(ref),96,replace=False))
    bounds=([0,.08,.16,.32,.64,1.001],[0,.15,.25,.40,.65,1.001])
    rows={}
    for mode in MODES:
        rows[mode]={}
        for age in AGES:
            x,f=states[mode,age],features[mode,age]
            point=(x-origin)@basis
            rows[mode][str(age)]=dict(
                cka_to_initial=cka(x,ref),cka_to_fixed_same_age=cka(x,states["fixed",age]),
                geometry=neighborhood(x,point,labels,groups), projected=point[picked].tolist(),
                cells=cells(f,bounds),
                gate_by_support=[float(f[labels==k,2].mean()) if np.any(labels==k) else None
                                 for k in range(len(LABELS))],
                gate_average=float(f[:,2].mean()))
    write(out,dict(seed=seed,tape=digest,targets=len(ref),documents=int(np.unique(groups).size),
                   class_counts=np.bincount(labels,minlength=4).tolist(),rows=rows,labels=LABELS,
                   projection_variance=float((values[:2]**2).sum()/(values**2).sum()),
                   projected_labels=labels[picked].tolist(),bins=bounds))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tape",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(2)
    analyze(a.tape,a.run,a.seed,a.out,torch.device(a.device))

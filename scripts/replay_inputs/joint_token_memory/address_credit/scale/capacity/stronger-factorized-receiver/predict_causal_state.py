"""Train an explicit causal predictor of the frozen longer-context residual."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import archived
from fit_stronger import read, sha, write
from replay_teacher_compression import metric_factor
from replay_stronger_teacher_span import derangement
from stronger_receiver import native_states

TRAIN=512
DEV=128
BATCH=4
BLOCKS=12
D=128
RANK=32
METHODS=("query","uniform","local")
DOSES=(.25,1.)


def prefix_blocks(model, text, projection):
    # The short input is text[:, -(256+1):-1]. Earlier memory stops before its first position.
    past=text[:, :max(0,text.size(1)-257)]
    tokens=model.get_input_embeddings()(past).float()
    return torch.stack([x.mean(1)@projection for x in tokens.tensor_split(BLOCKS,dim=1)],dim=1)


def local_query(states, projection):
    return states.float()@projection


def features(query, memory, kind):
    if kind=="query":
        q=torch.nn.functional.normalize(query,dim=-1)
        k=torch.nn.functional.normalize(memory,dim=-1)
        attention=(4*(q@k.transpose(1,2))).softmax(-1)
        readout=attention@memory
    elif kind=="uniform":
        readout=memory.mean(1,keepdim=True).expand_as(query)
    else:
        readout=torch.zeros_like(query)
    return torch.cat((query,readout,query*readout),dim=-1)


def collect(model,text,feat,target_width,fit_distribution=False):
    saved={k:[] for k in ("query","memory","delta","short","full")}
    mass=torch.zeros(model.config.vocab_size,device=text.device,dtype=torch.float64)
    for i in range(0,len(text),BATCH):
        x=text[i:i+BATCH]
        local=native_states(model,x,256,target_width)
        full=native_states(model,x,x.size(1)-1,target_width)
        saved["query"].append(local_query(local,feat))
        saved["memory"].append(prefix_blocks(model,x,feat))
        saved["delta"].append(full.float()-local.float())
        saved["short"].append(local)
        saved["full"].append(full)
        if fit_distribution:
            mass+=model.lm_head(local).float().softmax(-1).sum((0,1),dtype=torch.float64)
    return {k:torch.cat(v,dim=0) for k,v in saved.items()}, mass


def ridge(X, Y):
    flat=X.flatten(0,1).double()
    target=Y.flatten(0,1).double()
    center=flat.mean(0)
    spread=flat.std(0,unbiased=False).clamp_min(1e-6)
    standard=(flat-center)/spread
    gram=standard.T@standard/len(standard)
    diag=.01*torch.eye(gram.size(0),device=gram.device,dtype=gram.dtype)
    z0=target.mean(0)
    w=torch.linalg.solve(gram+diag,standard.T@(target-z0)/len(standard))
    return center,spread,z0,w


def infer(X, coefficients):
    c,s,o,w=coefficients
    return (((X.double()-c)/s)@w+o).float()


@torch.inference_mode()
def run(root,prior):
    pin=root/"CHECKPOINT_VERIFIED.json"
    cert=read(pin)
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    train,tbank,tr=archived(root,prior,"train",cert)
    dev,dbank,dr=archived(root,prior,"validation",cert)
    train=train[np.random.default_rng(912363).permutation(len(train))[:TRAIN]]
    ids=np.random.default_rng(631633).permutation(len(dev))[:DEV]
    dev=dev[ids]
    with np.load(prior/"tape"/"validation.npz",allow_pickle=False) as src:
        replacement=derangement(src["hosts"][ids])
    q=np.linalg.qr(np.random.default_rng(839676).standard_normal((model.config.hidden_size,D)),mode="reduced")[0]
    basis=torch.as_tensor(q,device="cuda",dtype=torch.float32)
    n=tbank.size(1)
    assert n==dbank.size(1)==128
    train_rows,mass=collect(model,train,basis,n,fit_distribution=True)
    train_residual=train_rows["delta"].flatten(0,1)
    cov=(train_residual.T@train_residual)/len(train_residual)
    f,_=metric_factor(model.lm_head.weight.detach().float(),(mass/mass.sum()).float())
    euclid=torch.linalg.eigh(cov).eigenvectors[:,-RANK:]
    change=f.T@cov@f
    weighted=torch.linalg.eigh((change+change.T)*.5).eigenvectors[:,-RANK:]
    undo=torch.linalg.solve_triangular(f.T,weighted,upper=True).T
    spaces={"euclidean":(euclid,euclid.T),"weighted":(f@weighted,undo)}
    fitted={}
    for mode,(encode,_) in spaces.items():
        reduced=train_rows["delta"]@encode
        for a in METHODS:
            fitted[mode,a]=ridge(features(train_rows["query"],train_rows["memory"],a),reduced)
    del train_rows
    test,_=collect(model,dev,basis,n)
    state_changes={}
    for mode,(encode,decode) in spaces.items():
        for a in METHODS:
            state_changes[f"{mode}/{a}"]=infer(features(test["query"],test["memory"],a),
                                             fitted[mode,a])@decode
        shuffled=features(test["query"],test["memory"][replacement],"query")
        state_changes[f"{mode}/shuffled"]=infer(shuffled,fitted[mode,"query"])@decode
        state_changes[f"{mode}/oracle"]=(test["delta"]@encode)@decode
    base_energy=float(test["delta"].square().double().sum())
    measures={}
    for a,shift in state_changes.items():
        measures[a]=dict(relative_squared_error=float((test["delta"]-shift).square().double().sum())/base_energy)
    arms={}
    for arm in ("short","full",*state_changes):
        for scale in (DOSES if arm in state_changes else (0.,)):
            nll=0.
            group=[]
            for i in range(0,len(dev),BATCH):
                sl=slice(i,i+BATCH)
                if arm in ("short","full"):
                    h=test[arm][sl]
                else:
                    h=(test["short"][sl].float()+scale*state_changes[arm][sl]).to(test["short"].dtype)
                lp=model.lm_head(h).float().log_softmax(-1)
                target=dev[sl,-n:]
                score=-lp.gather(-1,target[...,None]).squeeze(-1).double().sum(-1)
                nll+=float(score.sum())
                group.extend(score.cpu().tolist())
            arms[f"{arm}/{scale}"]=dict(nll=nll/(len(dev)*n),window_totals=group)
    write(root/"STRONGER_CAUSAL_STATE.json",dict(training=len(train)*n,targets=len(dev)*n,
         code=sha(Path(__file__)),declaration=sha(root/"STRONGER_CAUSAL_STATE.md"),
         tokenizer=cert["files"]["tokenizer.json"],checkpoint=sha(pin),rank=RANK,
         train=tr,validation=dr,arms=arms,residual_fit=measures))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    run(a.root,a.prior)

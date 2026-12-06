"""Isolate contextual key and value effects in residual-state prediction."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import archived
from fit_stronger import read, sha, write
from predict_causal_state import D, DEV, RANK, TRAIN, infer, ridge
from replay_stronger_teacher_span import derangement
from replay_teacher_compression import metric_factor
from score_nasa_natural import lexical_probability, nll
from stronger_receiver import native_states
from trace_causal_order import batches, block_layouts

ARMS=(("static","static"),("early","static"),("static","early"),("early","early"))


def query_features(query, keys, values):
    q=torch.nn.functional.normalize(query,dim=-1)
    k=torch.nn.functional.normalize(keys,dim=-1)
    weights=(4*(q@k.transpose(1,2))).softmax(-1)
    value=weights@values
    return torch.cat((query,value,query*value),dim=-1)


def intact_features(rows, arm):
    key,value=arm
    return query_features(rows["query"],rows[key],rows[value])


def contextual_prefix(model,text,layer):
    output=model.model(input_ids=text[:,:-1],use_cache=False,output_hidden_states=True)
    return output.last_hidden_state,output.hidden_states[layer][:,:text.size(1)-257]


def capture(model,text,projection,n,layer,*,distribution=False):
    mass=torch.zeros(model.config.vocab_size,device=text.device,dtype=torch.float64)
    saved={}
    for sl in batches(len(text)):
        x=text[sl]
        short=native_states(model,x,256,n)
        state, early=contextual_prefix(model,x,layer)
        static=model.get_input_embeddings()(x[:,:-257]).float()@projection
        row=dict(short=short,full=state[:,-n:],query=short.float()@projection,
                 static=block_layouts(static)["token"],early=early.float()@projection)
        for key,value in row.items():
            saved.setdefault(key,[]).append(value)
        if distribution:
            mass+=model.lm_head(short).float().softmax(-1).sum((0,1),dtype=torch.float64)
    return {k:torch.cat(value) for k,value in saved.items()},mass


def evaluate(model,text,rows,fitted,encode,decode,replacement):
    output={}
    expected=(rows["full"].float()-rows["short"].float())@encode
    for name in ("short","full","lexical","oracle"):
        total=[]
        for sl in batches(len(text)):
            target=text[sl,-128:]
            if name=="lexical":
                native=nll(model,rows["short"][sl],target).neg().exp()
                loss=-lexical_probability(native,text[sl],128).log()
            else:
                h=rows[name][sl] if name!="oracle" else (
                    rows["short"][sl].float()+expected[sl]@decode
                ).to(rows["short"].dtype)
                loss=nll(model,h,target)
            total.extend(loss.sum(-1).tolist())
        output[name]=dict(loss=total)
    for arm in fitted:
        key,value=arm
        q,k,v=rows["query"],rows[key],rows[value]
        for mode in ("intact","wrong-both","wrong-key","wrong-value"):
            read_k=k[replacement] if mode in ("wrong-both","wrong-key") else k
            read_v=v[replacement] if mode in ("wrong-both","wrong-value") else v
            prediction=infer(query_features(q,read_k,read_v),fitted[arm])
            shift=prediction@decode
            err=(prediction-expected).double().square().sum((1,2)).tolist()
            cosine=torch.nn.functional.cosine_similarity(
                    prediction,expected,dim=-1).double().sum(-1).tolist()
            for dose in ((.25,1.) if mode=="intact" else (.25,)):
                total=[]
                for sl in batches(len(text)):
                    target=text[sl,-128:]
                    h=(rows["short"][sl].float()+dose*shift[sl]).to(rows["short"].dtype)
                    total.extend(nll(model,h,target).sum(-1).tolist())
                label=f"{key}/{value}/{mode}/{dose}"
                output[label]=dict(loss=total,weighted_error=err,cosine=cosine)
    output["oracle"]["weighted_energy"]=expected.double().square().sum((1,2)).tolist()
    return output


@torch.inference_mode()
def run(root,prior,out):
    pin=root/"CHECKPOINT_VERIFIED.json"
    cert=read(pin)
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    layer=max(1,model.config.num_hidden_layers//4)
    train, train_bank,tr=archived(root,prior,"train",cert)
    dev, dev_bank,dr=archived(root,prior,"validation",cert)
    tr_ids=np.random.default_rng(912363).permutation(len(train))[:TRAIN]
    ids=np.random.default_rng(631633).permutation(len(dev))[:DEV]
    train,dev=train[tr_ids],dev[ids]
    n=train_bank.shape[1]
    assert n==dev_bank.shape[1]==128
    fixture=train[:BATCH_FOR_FIXTURE].clone()
    _,original=contextual_prefix(model,fixture,layer)
    fixture[:,-257:]=(fixture[:,-257:]+113)%model.config.vocab_size
    _,changed=contextual_prefix(model,fixture,layer)
    torch.testing.assert_close(original,changed,atol=0,rtol=0)
    with np.load(prior/"tape"/"validation.npz",allow_pickle=False) as source:
        hosts=source["hosts"][ids]
        replacement=derangement(hosts)
        _,groups=np.unique(hosts,return_inverse=True)
    q=np.linalg.qr(np.random.default_rng(839676).standard_normal((model.config.hidden_size,D)),
                   mode="reduced")[0]
    projection=torch.as_tensor(q,device="cuda",dtype=torch.float32)
    fit,mass=capture(model,train,projection,n,layer,distribution=True)
    difference=fit["full"].float()-fit["short"].float()
    flat=difference.flatten(0,1)
    cov=(flat.T@flat)/len(flat)
    factor,_=metric_factor(model.lm_head.weight.detach().float(),(mass/mass.sum()).float())
    weighted=factor.T@cov@factor
    basis=torch.linalg.eigh((weighted+weighted.T)*.5).eigenvectors[:,-RANK:]
    encode=factor@basis
    decode=torch.linalg.solve_triangular(factor.T,basis,upper=True).T
    reduced=difference@encode
    fitted={arm:ridge(intact_features(fit,arm),reduced) for arm in ARMS}
    del fit,difference,flat,reduced
    val,_=capture(model,dev,projection,n,layer)
    results=evaluate(model,dev,val,fitted,encode,decode,replacement)
    write(out/"CONTEXTUAL_HISTORY_READ.json",dict(code=sha(Path(__file__)),checkpoint=sha(pin),
          protocol=sha(out/"CONTEXTUAL_HISTORY_READ.md"),dataset="archival-validation",
          train=tr,validation=dr,groups=groups.tolist(),positions=len(dev)*n,training=len(train)*n,
          layer=layer,rank=RANK,results=results))


BATCH_FOR_FIXTURE=4


def fixture():
    q=torch.tensor([[[1.,0.]]])
    k=torch.eye(2)[None]
    v=torch.tensor([[[2.,0.],[0.,3.]]])
    expected=query_features(q,k,v)
    torch.testing.assert_close(query_features(q,k.flip((1,)),v.flip((1,))),expected)
    assert not torch.allclose(query_features(q,k.flip((1,)),v),expected)
    assert not torch.allclose(query_features(q,k,v.flip((1,))),expected)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("paths",nargs="*",type=Path)
    a=p.parse_args()
    fixture()
    if not a.fixture:
        if len(a.paths)!=3:
            p.error("checkpoint, archival tapes and output path are required")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        run(*a.paths)

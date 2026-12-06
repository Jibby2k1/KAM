"""Evaluate fixed residual readers on new natural reports and matched history substitutions."""

from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import archived
from fit_paired_residual import capture, paired_ridge, score
from fit_stronger import read, sha, write
from predict_causal_state import D, DEV, RANK, TRAIN, features, infer
from replay_stronger_teacher_span import derangement
from replay_teacher_compression import metric_factor
from stronger_receiver import native_states
from trace_causal_order import batches, block_layouts, reverse_earlier_tokens

LAYOUTS=("level","paired","incorrect")


def substitutions(host,year):
    same=np.arange(len(host))
    other=np.arange(len(host))
    for h in np.unique(host):
        group=np.flatnonzero(host==h)
        assert len(group)>1
        same[group]=np.roll(group,1)
    components=[]
    for y in np.unique(year):
        names=np.unique(host[year==y])
        assert len(names)>=2
        starts=range(0,len(names)-(3 if len(names)%2 else 0),2)
        groups=[names[i:i+2] for i in starts]
        if len(names)%2:
            groups.append(names[-3:])
        for group in groups:
            component=np.flatnonzero(np.isin(host,group))
            other[component]=component[derangement(host[component])]
            components.append(group.tolist())
    assert np.all(same!=np.arange(len(host))) and np.all(host[other]!=host)
    assert np.all(year[other]==year)
    return same,other,components


def lexical_probability(native,text,n):
    end=text.size(1)-1
    previous=torch.arange(end,device=text.device)
    time=torch.arange(text.size(1)-n,text.size(1),device=text.device)
    gap=time[:,None]-previous
    weights=torch.exp(-gap.float()/256.)*(gap>0)
    targets=text[:,-n:]
    identity=text[:,None,:end]==targets[:,:,None]
    cache=(weights*identity).sum(-1)/weights.sum(-1)
    return .95*native+.05*cache


def infer_from_archive(model, root, prior, cert):
    train, train_bank, tr=archived(root,prior,"train",cert)
    dev, dev_bank, dr=archived(root,prior,"validation",cert)
    train_ids=np.random.default_rng(912363).permutation(len(train))[:TRAIN]
    dev_ids=np.random.default_rng(631633).permutation(len(dev))[:DEV]
    train,dev=train[train_ids],dev[dev_ids]
    n=train_bank.shape[1]
    assert n==dev_bank.shape[1]==128
    with np.load(prior/"tape"/"train.npz",allow_pickle=False) as source:
        replacement=derangement(source["hosts"][train_ids])
    q=np.linalg.qr(np.random.default_rng(839676).standard_normal((model.config.hidden_size,D)),
                   mode="reduced")[0]
    projection=torch.as_tensor(q,device="cuda",dtype=torch.float32)
    intact,mass=capture(model,train,projection,n,fit=True)
    other,_=capture(model,reverse_earlier_tokens(train),projection,n,short=intact["short"])
    delta=(intact["full"].float()-intact["short"].float()).flatten(0,1)
    cov=(delta.T@delta)/len(delta)
    factor,_=metric_factor(model.lm_head.weight.detach().float(),(mass/mass.sum()).float())
    cov=factor.T@cov@factor
    basis=torch.linalg.eigh((cov+cov.T)*.5).eigenvectors[:,-RANK:]
    encode=factor@basis
    decode=torch.linalg.solve_triangular(factor.T,basis,upper=True).T
    targets=[(row["full"].float()-intact["short"].float())@encode for row in (intact,other)]
    fitted=paired_ridge(intact["features"],other["features"],*targets,replacement)
    del intact, other, delta, targets
    archive,_=capture(model,dev,projection,n)
    values=score(model,dev,archive,fitted,n,decode)
    return projection,encode,decode,fitted,{k:sum(v)/(len(dev)*n) for k,v in values.items()},tr,dr


def nll(model,hidden,target):
    scores=model.lm_head(hidden).float().log_softmax(-1)
    return -scores.gather(-1,target[...,None]).squeeze(-1).double()


def score_source(model,tokens,projection,encode,decode,fitted,hosts,years):
    same,other,components=substitutions(hosts,years)
    report=defaultdict(lambda:defaultdict(float))
    n=128
    for sl in batches(len(tokens)):
        intact=tokens[sl]
        gold=intact[:,-n:]
        h=native_states(model,intact,256,n)
        short=nll(model,h,gold)
        fields={"n":torch.ones_like(short),"short":short}
        q=h.float()@projection
        desired=None
        for name,split in (("intact",None),("same",same),("other",other)):
            if split is not None:
                edited=torch.cat((tokens[split[sl],:-257],intact[:,-257:]),dim=1)
                torch.testing.assert_close(native_states(model,edited,256,n),h,rtol=0,atol=0)
            else:
                edited=intact
            full=native_states(model,edited,edited.size(1)-1,n)
            fields[f"full/{name}"]=nll(model,full,gold)
            fields[f"lexical/{name}"]=-lexical_probability(short.neg().exp(),edited,n).log()
            tagged=block_layouts(model.get_input_embeddings()(edited[:,:-257]).float()@projection)["token"]
            x=features(q,tagged,"query")
            if name=="intact":
                desired=(full.float()-h.float())@encode
                fields["oracle/intact"]=nll(model,(h.float()+desired@decode).to(h.dtype),gold)
            for arm in (LAYOUTS if name=="intact" else ("paired",)):
                estimate=infer(x,fitted[arm])
                shift=estimate@decode
                for dose in ((.25,1.) if name=="intact" else (.25,)):
                    fields[f"{arm}/{name}/{dose}"]=nll(model,(h.float()+dose*shift).to(h.dtype),gold)
                if name=="intact":
                    fields[f"{arm}/weighted_error"]=(estimate-desired).double().square().sum(-1)
                    fields[f"{arm}/cosine"]=torch.nn.functional.cosine_similarity(
                        estimate,desired,dim=-1).double()
        fields["oracle/weighted_energy"]=desired.double().square().sum(-1)
        history=intact[:,:-257]
        recent=intact[:,-257:-1]
        now=torch.arange(257-n,257,device=tokens.device)
        available=torch.arange(256,device=tokens.device)[None,:] < now[:,None]
        older=(history[:,None,:]==gold[...,None]).any(-1)
        newer=((recent[:,None,:]==gold[...,None])&available).any(-1)
        remote=older & ~newer
        fields["remote_n"]=remote.double()
        for arm in ("short","full/intact","lexical/intact","paired/intact/0.25"):
            fields[f"remote/{arm}"]=fields[arm]*remote
        values=torch.stack([v.sum(-1) for v in fields.values()],dim=-1).tolist()
        for key,row in zip(hosts[sl],values,strict=True):
            for metric,value in zip(fields,row,strict=True):
                report[str(key)][metric]+=value
    return report,components


@torch.inference_mode()
def run(root,prior,out,paired,order):
    pdf=out/"NASA_SOURCE.json"
    tape=out/"NASA_HELD.npz"
    pin=root/"CHECKPOINT_VERIFIED.json"
    seal=read(out/"NASA_SCORE_SEAL.json")
    assert seal["protocol"]==sha(out/"NASA_NATURAL_SCORING.md")
    assert seal["source"]==sha(pdf) and seal["script"]==sha(Path(__file__))
    assert seal["archived_fit_code"]==sha(paired/"fit_paired_residual.py")
    assert seal["archived_order_code"]==sha(order/"trace_causal_order.py")
    archived_receipt=paired/"PAIRED_RESIDUAL_TEACHER.json"
    assert seal["archived_receipt"]==sha(archived_receipt)
    archived_run=read(archived_receipt)
    assert archived_run["code"]==seal["archived_fit_code"] and archived_run["checkpoint"]==sha(pin)
    source=read(pdf)
    assert source["protocol"]==sha(out/"NASA_NATURAL_TRANSFER.md")
    cert=read(pin)
    assert source["tokenizer"]==cert["files"]["tokenizer.json"]
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    projection,encode,decode,fitted,dev,tr,dr=infer_from_archive(model,root,prior,cert)
    assert tuple(archived_run["train"])==tr and tuple(archived_run["validation"])==dr
    assert max(abs(dev[k]-sum(v)/archived_run["targets"]) for k,v in archived_run["likelihood"].items())<1e-8
    assert sha(tape)==source["tape"]
    with np.load(tape,allow_pickle=False) as rows:
        tokens=torch.as_tensor(rows["tokens"].astype(np.int64),device="cuda")
        ids=rows["hosts"]
    years=np.asarray([source["reports"][k]["published"][:4] for k in ids])
    report,components=score_source(model,tokens,projection,encode,decode,fitted,ids,years)
    assert sum(row["n"] for row in report.values())==source["positions"]
    write(out/"NASA_NATURAL_RESULTS.json",dict(archive_parity=dev,source=seal["source"],
          code=seal["script"],protocol=seal["protocol"],seal=sha(out/"NASA_SCORE_SEAL.json"),
          reports=report,donor_components=components))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","prior","out","paired","order"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    run(a.root,a.prior,a.out,a.paired,a.order)

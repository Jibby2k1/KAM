"""Paired final-state adapters on the pinned pretrained Transformer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_stronger import SEEDS, read, sha, write
from stronger_receiver import StrongerReceiver, native_states

ARMS = ("factorized","mixture","adapter_only")
BATCH = 8
PASSES = 2


def archived(root, prior, role, receipt):
    tape, bank = prior/"tape", prior/"bank"
    tr, br = read(tape/"receipt.json"), read(bank/"receipt.json")
    assert tr["tokenizer_bytes"] == receipt["files"]["tokenizer.json"]
    assert br["tape"] == sha(tape/"receipt.json")
    f, bf = tape/f"{role}.npz", bank/f"{role}.npy"
    assert sha(f)==tr["roles"][role]["sha256"] and sha(bf)==br["roles"][role]["hash"]
    with np.load(f,allow_pickle=False) as a:
        raw = torch.as_tensor(a["tokens"].astype(np.int64),device="cuda")
    addr = torch.as_tensor(np.load(bf,allow_pickle=False).astype(np.int64),device="cuda")
    return raw, addr, (sha(f),sha(bf))


def probability(model, head, arm, states, emb, text, bank, dims):
    revised = head.adjust_states(states)
    lp = model.lm_head(revised).float().log_softmax(-1)
    truth = text[:, -bank.size(1):]
    if arm=="adapter_only":
        return lp.gather(-1,truth[..., None]).squeeze(-1)
    cache = head.cache(text,bank,revised,emb,lexical_dose=dims["lexical"],
                       global_dose=dims["global_dose"])
    pred, _ = head.readout(lp,cache,truth)
    return pred.log()


@torch.inference_mode()
def development(model, heads, rows, dose):
    text, bank = rows
    results = dict.fromkeys(ARMS,0.)
    for i in range(0,len(text),BATCH):
        x,b=text[i:i+BATCH],bank[i:i+BATCH]
        states=native_states(model,x,256,b.size(1))
        emb=model.get_input_embeddings()(x)
        for arm,head in heads.items():
            results[arm] -= float(probability(model,head,arm,states,emb,x,b,dose).double().sum())
    return {k:v/(len(text)*bank.size(1)) for k,v in results.items()}


def state_save(root, name, step, model):
    path=root/f"{name}-{step}.pt"
    assert not path.exists()
    temp=path.with_suffix(".tmp")
    torch.save(model.state_dict(),temp)
    temp.replace(path)
    return sha(path)


def fit(root, prior, seed):
    chk = root/"CHECKPOINT_VERIFIED.json"
    verified = read(chk)
    assert all(sha(root/"checkpoint"/k)==v for k,v in verified["files"].items())
    commission = read(root/"STRONGER_QUALIFIED.json")
    assert commission["checkpoint_receipt"]==sha(chk)
    assert commission["receiver"]==sha(root/"stronger_receiver.py")
    dosepath=root/"CALIBRATED_DOSES.json"
    dose=read(dosepath)["matched"]
    assert (dose["lexical"],dose["global_dose"])==(.025,.010)
    train, bank, tr=archived(root,prior,"train",verified)
    valid, vbank, vr=archived(root,prior,"validation",verified)
    chosen=np.random.default_rng(631633).permutation(len(valid))[:128]
    assert len(train)==1024 and len(chosen)==128
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    hidden=model.config.hidden_size
    heads={a:StrongerReceiver(hidden,"mixture" if a=="adapter_only" else a,seed,True).cuda()
           for a in ARMS}
    for name in ("query","key","readout"):
        getattr(heads["adapter_only"],name).requires_grad_(False)
    params={a:[p for p in h.parameters() if p.requires_grad] for a,h in heads.items()}
    sizes={a:sum(p.numel() for p in pset) for a,pset in params.items()}
    assert sizes["factorized"]==sizes["mixture"]==327696
    opts={a:torch.optim.AdamW(p,lr=.0003,weight_decay=0.) for a,p in params.items()}
    rng=np.random.default_rng(seed)
    order=np.stack([rng.permutation(len(train)) for _ in range(PASSES)]).astype("<i8")
    order_id=hashlib.sha256(order.tobytes()).hexdigest()
    device_order=torch.as_tensor(order,device="cuda")
    folder=root/"joint"/str(seed)
    folder.mkdir(parents=True,exist_ok=False)
    metrics=[]
    for epoch in range(PASSES+1):
        validation=development(model,heads,(valid[chosen],vbank[chosen]),dose)
        if epoch==0:
            assert abs(validation["factorized"]-validation["mixture"])<1e-6
        states={a:state_save(folder,a,epoch,h) for a,h in heads.items()}
        metrics.append(dict(epoch=epoch,targets=epoch*len(train)*bank.size(1),
                            nll=validation,weights=states))
        if epoch==PASSES:
            break
        for idx in device_order[epoch].split(BATCH):
            x,b=train[idx],bank[idx]
            with torch.no_grad():
                shared=native_states(model,x,256,b.size(1))
                emb=model.get_input_embeddings()(x)
            for arm,head in heads.items():
                opt=opts[arm]
                opt.zero_grad(set_to_none=True)
                logp=probability(model,head,arm,shared,emb,x,b,dose)
                loss=-logp.mean()
                assert bool(torch.isfinite(loss))
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(params[arm],1.)
                assert bool(torch.isfinite(norm))
                opt.step()
    assert all(p.grad is None for p in model.parameters())
    write(folder/"receipt.json",dict(seed=seed,dose=sha(dosepath),checkpoint=sha(chk),
          protocol=sha(root/"STRONGER_JOINT.md"),code=sha(Path(__file__)),order=order_id,
          train=tr,validation=vr,params=sizes,gpu=torch.cuda.get_device_name(),
          peak_memory=torch.cuda.max_memory_allocated(),history=metrics))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    fit(a.root,a.prior,a.seed)

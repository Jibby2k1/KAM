"""Separate selector learning from final-state drift with a frozen contextual decoder."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import BATCH, PASSES, SEEDS, archived, state_save
from fit_stronger import read, sha, write
from stronger_receiver import StrongerReceiver, native_states

ARM = [(selector, receiver) for selector in ("learned","fixed")
       for receiver in ("factorized","mixture")]


def logs(head, body, x, bank, states, embed, dose):
    cache = head.cache(x,bank,states,embed,lexical_dose=dose["lexical"],
                       global_dose=dose["global_dose"])
    target=x[:, -bank.size(1):]
    p,_=head.readout(body,cache,target)
    return p.log(),cache


@torch.inference_mode()
def evaluate(backbone, models, rows, dose, lexical):
    seq, bank = rows
    result={a:np.zeros(3,dtype=float) for a in models}
    native, lex = 0.,0.
    eligibility=0
    for i in range(0,len(seq),BATCH):
        x,b=seq[i:i+BATCH],bank[i:i+BATCH]
        targets=b.size(1)
        truth=x[:, -targets:]
        states=native_states(backbone,x,256,targets)
        embed=backbone.get_input_embeddings()(x)
        body=backbone.lm_head(states).float().log_softmax(-1)
        target_lp=body.gather(-1,truth[...,None]).squeeze(-1)
        native -= float(target_lp.double().sum())
        positions=torch.arange(1,x.size(1)-1,device=x.device)[None,:]
        time=torch.arange(x.size(1)-targets,x.size(1),device=x.device)[:,None]
        possible=((positions<time)&(x[:,None,1:-1]==truth[...,None])).any(-1)
        base_eligible=None
        for a,model in models.items():
            pred,info=logs(model,body,x,b,states,embed,dose)
            observed=(truth[...,None]==info["old"])&info["valid"]
            hit=(truth[...,None]==info["new"]).any(-1)
            if base_eligible is None:
                base_eligible=possible&~observed.any(-1)
                eligibility+=int(base_eligible.sum())
                amount=lexical*info["valid"].any(-1)
                lex_prob=(1-amount)*target_lp.exp()+amount*(observed*info["old_w"]).sum(-1)
                lex-=float(lex_prob.double().log().sum())
            else:
                assert torch.equal(base_eligible,possible&~observed.any(-1))
            result[a]+=np.array([-float(pred.double().sum()),int(hit.sum()),int((base_eligible&hit).sum())])
    n=len(seq)*bank.size(1)
    return dict(native_nll=native/n,lexical_nll=lex/n,eligible=eligibility,targets=n,
                arms={a:dict(nll=z[0]/n,recovered=int(z[2]),hits=int(z[1])) for a,z in result.items()})


def run(root,prior,seed):
    checkpoint=root/"CHECKPOINT_VERIFIED.json"
    verified=read(checkpoint)
    assert all(sha(root/"checkpoint"/k)==v for k,v in verified["files"].items())
    dosepath=root/"CALIBRATED_DOSES.json"
    d=read(dosepath)
    dose=d["matched"]
    assert (dose["lexical"],dose["global_dose"])==(.025,.01)
    seq,bank,tape=archived(root,prior,"train",verified)
    dev,mb,dev_tape=archived(root,prior,"validation",verified)
    selected=np.random.default_rng(631633).permutation(len(dev))[:128]
    backbone=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    models={f"{category}-{arm}":StrongerReceiver(backbone.config.hidden_size,arm,seed,
                         category=="learned").cuda() for category,arm in ARM}
    for h in models.values():
        h.down.requires_grad_(False)
        h.up.requires_grad_(False)
    trainable={k:[p for p in h.parameters() if p.requires_grad] for k,h in models.items()}
    sizes={k:sum(p.numel() for p in arr) for k,arr in trainable.items()}
    for mode in ("factorized","mixture"):
        assert sizes[f"learned-{mode}"]==196624 and sizes[f"fixed-{mode}"]==16
    opts={k:torch.optim.AdamW(v,lr=.0003,weight_decay=0.) for k,v in trainable.items()}
    rng=np.random.default_rng(seed)
    order=np.stack([rng.permutation(len(seq)) for _ in range(PASSES)]).astype("<i8")
    previous=read(root/"joint"/str(seed)/"receipt.json")
    order_hash=hashlib.sha256(order.tobytes()).hexdigest()
    assert order_hash==previous["order"]
    folder=root/"selector_ablation"/str(seed)
    folder.mkdir(parents=True,exist_ok=False)
    history=[]
    for epoch in range(PASSES+1):
        scores=evaluate(backbone,models,(dev[selected],mb[selected]),dose,d["lexical"]["lexical"])
        if epoch==0:
            initial=[row["nll"] for row in scores["arms"].values()]
            np.testing.assert_allclose(initial,initial[0],rtol=0,atol=1e-7)
            np.testing.assert_allclose(initial[0],previous["history"][0]["nll"]["factorized"],
                                       rtol=0,atol=3e-7)
        weights={a:state_save(folder,a,epoch,h) for a,h in models.items()}
        history.append(dict(epoch=epoch,exposure=epoch*len(seq)*bank.size(1),dev=scores,weights=weights))
        if epoch==PASSES:
            break
        for idx in torch.as_tensor(order[epoch],device="cuda").split(BATCH):
            x,b=seq[idx],bank[idx]
            with torch.no_grad():
                states=native_states(backbone,x,256,b.size(1))
                embed=backbone.get_input_embeddings()(x)
                body=backbone.lm_head(states).float().log_softmax(-1)
            for key,head in models.items():
                opt=opts[key]
                opt.zero_grad(set_to_none=True)
                pred,_=logs(head,body,x,b,states,embed,dose)
                loss=-pred.mean()
                assert bool(torch.isfinite(loss))
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(trainable[key],1.)
                assert bool(torch.isfinite(norm))
                opt.step()
    write(folder/"receipt.json",dict(seed=seed,checkpoint=sha(checkpoint),dose=sha(dosepath),
           protocol=sha(root/"STRONGER_SELECTOR_ABLATION.md"),code=sha(Path(__file__)),
           trainable=sizes,train=tape,validation=dev_tape,order=order_hash,trajectory=history,
           gpu=torch.cuda.get_device_name()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.seed)

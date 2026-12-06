"""Measure signed adapter movement and log-partition curvature on archived validation."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import ARMS, BATCH, PASSES, SEEDS, archived
from fit_stronger import read, sha, write
from stronger_receiver import StrongerReceiver, native_states


def decompose(base, adapted, target):
    lp0 = base.log_softmax(-1)
    lp1 = adapted.log_softmax(-1)
    delta = adapted-base
    expected = (lp0.exp()*delta).sum(-1)
    shift = delta.gather(-1,target[...,None]).squeeze(-1)
    linear = expected-shift
    remainder = torch.logsumexp(lp0+delta,-1)-expected
    actual = (lp0-lp1).gather(-1,target[...,None]).squeeze(-1)
    assert bool((remainder>=-4e-6).all())
    torch.testing.assert_close(actual,linear+remainder,atol=5e-6,rtol=0)
    return actual,linear,remainder


@torch.inference_mode()
def replay(root, prior, seed):
    c=root/"CHECKPOINT_VERIFIED.json"
    cert=read(c)
    assert all(sha(root/"checkpoint"/k)==v for k,v in cert["files"].items())
    folder=root/"joint"/str(seed)
    receipt=read(folder/"receipt.json")
    assert receipt["seed"]==seed and receipt["checkpoint"]==sha(c)
    x, bank, checksum=archived(root,prior,"validation",cert)
    assert tuple(receipt["validation"])==checksum
    rows=np.random.default_rng(631633).permutation(len(x))[:128]
    x, bank=x[rows],bank[rows]
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
          torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    heads={a:StrongerReceiver(model.config.hidden_size,"mixture" if a=="adapter_only" else a,
                              seed,False).cuda().eval() for a in ARMS}
    names=("observed_nll_change","first_order","curvature","relative_state_shift")
    out={}
    for step in range(PASSES+1):
        stats={a:[] for a in ARMS}
        for a,head in heads.items():
            file=folder/f"{a}-{step}.pt"
            assert sha(file)==receipt["history"][step]["weights"][a]
            head.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
        for i in range(0,len(x),BATCH):
            text,mem=x[i:i+BATCH],bank[i:i+BATCH]
            n=mem.size(1)
            target=text[:, -n:]
            native=native_states(model,text,256,n)
            before=model.lm_head(native).float()
            for a,h in heads.items():
                state=h.adjust_states(native)
                after=model.lm_head(state).float()
                move=(state.float()-native.float()).norm(dim=-1)/native.float().norm(dim=-1).clamp_min(1e-8)
                pieces=decompose(before,after,target)
                stats[a].append(torch.stack((*pieces,move),-1).flatten(0,1).cpu().numpy())
        measures={}
        for a,v in stats.items():
            values=np.concatenate(v,axis=0)
            measures[a]={k:dict(mean=float(values[:, j].astype(np.float64).mean()),
                               quantiles=np.quantile(values[:, j],[.1,.5,.9]).tolist())
                         for j,k in enumerate(names)}
            if step==0:
                assert np.max(np.abs(values))<=4e-6
        out[str(step)]=measures
    folder=root/"joint"/"logit_curvature"
    folder.mkdir(exist_ok=True)
    write(folder/f"{seed}.json",dict(seed=seed,targets=len(x)*bank.size(1),source="archival-validation",
          fit=sha(root/"joint"/str(seed)/"receipt.json"),code=sha(Path(__file__)),results=out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    replay(a.root,a.prior,a.seed)

"""Test fixed logit-interpolation doses without changing the trained selector."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import ARMS, BATCH, PASSES, SEEDS, archived
from fit_stronger import read, sha, write
from stronger_receiver import StrongerReceiver, native_states

SCALES=(0.,.125,.25,.5,1.)


@torch.inference_mode()
def run(root, prior, seed):
    pin=root/"CHECKPOINT_VERIFIED.json"
    cert=read(pin)
    assert all(sha(root/"checkpoint"/f)==stamp for f,stamp in cert["files"].items())
    folder=root/"joint"/str(seed)
    fitpath=folder/"receipt.json"
    fit=read(fitpath)
    bypasspath=root/"joint"/"bypass"/f"{seed}.json"
    bypass=read(bypasspath)
    assert fit["checkpoint"]==sha(pin) and bypass["record"]==sha(fitpath)
    dosepath=root/"CALIBRATED_DOSES.json"
    assert fit["dose"]==sha(dosepath)
    dose=read(dosepath)["matched"]
    x,bank,check=archived(root,prior,"validation",cert)
    assert tuple(fit["validation"])==check
    selected=np.random.default_rng(631633).permutation(len(x))[:128]
    x,bank=x[selected],bank[selected]
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    heads={}
    for arm in ARMS:
        head=StrongerReceiver(model.config.hidden_size,"mixture" if arm=="adapter_only" else arm,
                             seed,False).cuda().eval()
        f=folder/f"{arm}-{PASSES}.pt"
        assert sha(f)==fit["history"][-1]["weights"][arm]
        head.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"))
        heads[arm]=head
    total={a:np.zeros((len(SCALES),3),dtype=np.float64) for a in ARMS}
    n=bank.size(1)
    for i in range(0,len(x),BATCH):
        text,b=x[i:i+BATCH],bank[i:i+BATCH]
        truth=text[:, -n:]
        states=native_states(model,text,256,n)
        emb=model.get_input_embeddings()(text)
        baseline=model.lm_head(states).float()
        lp0=baseline.log_softmax(-1)
        native=lp0.exp()
        for name,head in heads.items():
            adjusted=head.adjust_states(states)
            logits=model.lm_head(adjusted).float()
            update=logits-baseline
            if name!="adapter_only":
                cache=head.cache(text,b,adjusted,emb,lexical_dose=dose["lexical"],
                                 global_dose=dose["global_dose"])
            for j,scale in enumerate(SCALES):
                shifted=baseline+scale*update
                if scale==1:
                    shifted=logits
                lp=shifted.log_softmax(-1)
                language=-lp.gather(-1,truth[...,None]).squeeze(-1)
                divergence=(native*(lp0-lp)).sum(-1)
                assert bool((divergence>=-5e-6).all())
                if name=="adapter_only":
                    event=language
                else:
                    prob,_=head.readout(lp,cache,truth)
                    event=-prob.log()
                total[name][j]+=[float(z.double().sum()) for z in (event,language,divergence)]
    values={}
    for a,raw in total.items():
        score=raw/(len(x)*n)
        np.testing.assert_allclose(score[-1,0],fit["history"][-1]["nll"][a],rtol=0,atol=3e-7)
        np.testing.assert_allclose(score[0,0],bypass["scores"]["2"][a]["bypass_context"],
                                   rtol=0,atol=3e-7)
        values[a]=[dict(scale=s,nll=float(row[0]),native_nll=float(row[1]),native_kl=float(row[2]))
                   for s,row in zip(SCALES,score,strict=True)]
    out=root/"joint"/"ray"
    out.mkdir(exist_ok=True)
    write(out/f"{seed}.json",dict(seed=seed,targets=len(x)*n,source="archival-validation",
          fit=sha(fitpath),bypass=sha(bypasspath),protocol=sha(root/"STRONGER_LOGIT_RAY.md"),
          code=sha(Path(__file__)),values=values))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.root,a.prior,a.seed)

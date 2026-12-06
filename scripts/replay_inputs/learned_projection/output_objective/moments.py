"""Exact full-teacher sufficient statistics in the locked training basis."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import linear

from capture import BATCH,LOCAL,logits
from learn_capture import load_model
from learn_score import signature
from prepare import TARGETS,WINDOW,sha_file
from readout import read,write


@torch.inference_mode()
def run(prior,previous,study,role):
    assert signature(study,previous)==read(study/"SEALED.json")
    tape=prior/"tape"/f"{role}.npz"
    receipt=read(prior/"tape"/"receipt.json")
    assert receipt["roles"][role]["sha256"]==sha_file(tape)
    capture_path=study/"features"/f"{role}.npz"
    assert sha_file(capture_path)==read(study/"features"/f"{role}.json")["sha256"]
    with np.load(capture_path,allow_pickle=False) as z:
        captured=z["local"]
        captured_full=z["full"]
    with np.load(tape,allow_pickle=False) as z:
        tokens=z["tokens"]
    mod,checkpoint=load_model(prior)
    dec=mod.get_output_embeddings().weight.float()
    with np.load(study/"basis.npz",allow_pickle=False) as z:
        lift=dec@torch.as_tensor(z["pca"],device="cuda")
    lift2=lift.square()
    stats={}
    cursor=0
    observed=0.
    for j in range(0,len(tokens),BATCH):
        raw=torch.as_tensor(tokens[j:j+BATCH].astype(np.int64),device="cuda")
        small=logits(mod,raw[:,-LOCAL-1:-1],WINDOW-LOCAL-1)[:,-TARGETS:].float()
        full=logits(mod,raw[:,:-1],0)[:,-TARGETS:].float()
        p=linear(small,dec).log_softmax(-1)
        r=linear(full,dec).log_softmax(-1)
        use=raw[:,-p.shape[1]:,None]
        p_true=p.gather(-1,use).flatten()
        r_true=r.gather(-1,use).flatten()
        used=slice(cursor,cursor+len(p_true))
        cursor+=len(p_true)
        known_p=torch.as_tensor(captured[used],device="cuda")
        known_r=torch.as_tensor(captured_full[used],device="cuda")
        observed=max(observed,float((p_true-known_p).abs().max()),float((r_true-known_r).abs().max()))
        assert observed<=1e-4,(role,j,observed)
        rp,pp=r.exp(),p.exp()
        r_mean=rp@lift
        p_mean=pp@lift
        delta=r_mean-p_mean
        var=(pp@lift2-p_mean.square()).clamp_min(0)
        k=(rp*(r-p)).sum(-1)
        h=-(rp*r).sum(-1)
        fields=dict(teacher_moment=r_mean,teacher_minus_cropped=delta,
                    fisher_diag=var,full_to_cropped_kl=k,teacher_entropy=h)
        for name,t in fields.items():
            assert torch.isfinite(t).all()
            v=t.cpu().numpy()
            stats.setdefault(name,[]).append(v.reshape(-1,*v.shape[2:]))
    assert cursor==len(captured)
    out=study/"output_objective"/f"{role}-moments.npz"
    np.savez(out,**{k:np.concatenate(v) for k,v in stats.items()})
    write(out.with_suffix(".json"),dict(sha256=sha_file(out),role=role,targets=cursor,checkpoint=checkpoint,
          input_role=sha_file(study/"features"/f"{role}.json"),basis=sha_file(study/"basis.json"),
          tape=sha_file(tape),max_logprob_difference=observed))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prior","previous","study"):
        p.add_argument(k,type=Path)
    p.add_argument("role",choices=("train","validation"))
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.previous,a.study,a.role)

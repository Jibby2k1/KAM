"""Replay a frozen final-state adapter bypass on archived development only."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from fit_joint_stronger import ARMS, BATCH, PASSES, SEEDS, archived
from fit_stronger import read, sha, write
from stronger_receiver import StrongerReceiver, native_states

VARIANTS = ("intact","bypass_context","bypass_selector_state","bypass_both")


@torch.inference_mode()
def replay(root,prior,seed):
    chk=root/"CHECKPOINT_VERIFIED.json"
    verified=read(chk)
    assert all(sha(root/"checkpoint"/k)==v for k,v in verified["files"].items())
    folder=root/"joint"/str(seed)
    record=read(folder/"receipt.json")
    assert record["checkpoint"]==sha(chk) and record["seed"]==seed
    dose_path=root/"CALIBRATED_DOSES.json"
    assert record["dose"]==sha(dose_path)
    dose=read(dose_path)["matched"]
    x, b, validation=archived(root,prior,"validation",verified)
    assert tuple(record["validation"])==validation
    selected=np.random.default_rng(631633).permutation(len(x))[:128]
    x,b=x[selected],b[selected]
    model=AutoModelForCausalLM.from_pretrained(root/"checkpoint",local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    heads={a:StrongerReceiver(model.config.hidden_size,"mixture" if a=="adapter_only" else a,
                              seed,False).cuda().eval() for a in ARMS}
    measurements={}
    n=b.size(1)
    for step in (0,PASSES):
        checkpoint=record["history"][step]
        totals={a:dict.fromkeys(VARIANTS,0.) for a in ARMS}
        for arm,h in heads.items():
            file=folder/f"{arm}-{step}.pt"
            assert sha(file)==checkpoint["weights"][arm]
            h.load_state_dict(torch.load(file,weights_only=True,map_location="cpu"))
        for i in range(0,len(x),BATCH):
            text, bank=x[i:i+BATCH], b[i:i+BATCH]
            y=text[:,-n:]
            initial=native_states(model,text,256,n)
            embed=model.get_input_embeddings()(text)
            native=model.lm_head(initial).float().log_softmax(-1)
            for arm,h in heads.items():
                corrected=h.adjust_states(initial)
                adapted=model.lm_head(corrected).float().log_softmax(-1)
                if arm=="adapter_only":
                    for name,lp in zip(VARIANTS,(adapted,native,adapted,native),strict=True):
                        totals[arm][name]-=float(lp.gather(-1,y[...,None]).double().sum())
                    continue
                info=[h.cache(text,bank,s,embed,lexical_dose=dose["lexical"],global_dose=dose["global_dose"])
                      for s in (corrected,initial)]
                for name,lp,c in zip(VARIANTS,(adapted,native,adapted,native),
                                     (info[0],info[0],info[1],info[1]),strict=True):
                    prob=h.readout(lp,c,y)[0]
                    totals[arm][name]-=float(prob.log().double().sum())
        normalized={a:{k:v/(len(x)*n) for k,v in r.items()} for a,r in totals.items()}
        for arm,row in normalized.items():
            np.testing.assert_allclose(row["intact"],checkpoint["nll"][arm],atol=3e-7,rtol=0)
            if step==0:
                np.testing.assert_allclose(list(row.values()),row["intact"],atol=3e-7,rtol=0)
        measurements[str(step)]=normalized
    out=root/"joint"/"bypass"
    out.mkdir(exist_ok=True)
    write(out/f"{seed}.json",dict(seed=seed,targets=len(x)*n,record=sha(folder/"receipt.json"),
                                scores=measurements,code=sha(Path(__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("seed",type=int,choices=SEEDS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    replay(a.root,a.prior,a.seed)

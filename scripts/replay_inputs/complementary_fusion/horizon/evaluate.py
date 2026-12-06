"""Score paired context horizons with the unchanged learned fusion."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import bank
from capture_complement import archived_copy
from features import nested_fields
from fit_complement import features
from learn_capture import load_model
from prepare import TARGETS,sha_file
from readout import SEEDS,read,write
from score_complement import as_model,signature


WIDTHS=(1024,4096,8192)


@torch.inference_mode()
def run(prior,previous,learned,root,width):
    seal=root/"SEALED.json"
    assert signature(root)==read(seal)
    study=root/"length"
    spec=read(study/"nested.json")
    assert sha_file(study/"nested.npz")==spec["nested"]
    with np.load(study/"nested.npz",allow_pickle=False) as d:
        raw=d["tokens"]
        groups=d["groups"]
    identity=hashlib.sha256(raw[:,-TARGETS:].astype("<u2",copy=False).tobytes()).hexdigest()
    raw=raw[:,-width:]
    bank.WINDOW=width  # Apply the original frozen bank policy on this explicit horizon.
    address=np.stack([bank.address(row) for row in raw])
    model,_=load_model(prior)
    basis,copy=archived_copy(prior,previous,learned)
    dec=model.get_output_embeddings().weight.float()
    embed=model.get_input_embeddings().weight.float()@basis
    chosen={s:read(root/"fits"/f"{s}.json")["arms"]["dot"]["selected"] for s in SEEDS}
    gate={s:as_model(chosen[s]["fit"],basis.device) if chosen[s]["fit"] else None for s in SEEDS}
    totals={s:defaultdict(lambda:np.zeros(10)) for s in SEEDS}
    lexical_clock=[]
    before=perf_counter()
    for lo in range(0,len(raw),2):
        ids=slice(lo,lo+2)
        d=nested_fields(model,dec,embed,basis,copy,raw[ids],address[ids],spec["max_length"])
        lexical_clock.append(d["local"].double().cpu().numpy())
        q=torch.arange(width-TARGETS,width,device=basis.device)[None,:,None]
        age=q-d["dot_position"]
        for s in SEEDS:
            p=features(d,"dot",s)
            if gate[s] is None:
                probs=p[3]
                mass=torch.zeros_like(probs)
            else:
                probs,_,mass=gate[s](*p)
            hit=d["dot_gold"]
            added=(hit&(d["dot_position"]+spec["max_length"]-width<spec["max_length"]-1024)).any(-1)
            extra=added&~d["lex_hit"]
            assert torch.all(age>0)
            stats=torch.stack((torch.ones_like(probs),-d["local"],-d["full"],-d[f"copy_{s}"],
              -probs.log(),hit.any(-1),d["lex_hit"],added,extra,mass),-1).double().sum(1).cpu().numpy()
            for name,stat in zip(groups[ids],stats,strict=True):
                totals[s][str(name)]+=stat
    nll_clock=np.concatenate(lexical_clock)
    np.save(study/f"{width}-cropped.npy",nll_clock,allow_pickle=False)
    write(study/f"{width}.json",dict(width=width,targets=int(nll_clock.size),target_identity=identity,
        nested=spec["nested"],pretrained_seal=sha_file(seal),elapsed=perf_counter()-before,
        columns=("tokens","cropped","full","adaptive","fusion","dot_hit","lex_hit","reached_beyond_1k",
                 "extended_only_vs_lex","gate"),
        seeds={str(s):{k:v.tolist() for k,v in sorted(rows.items())} for s,rows in totals.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("prior","previous","learned","root"):
        p.add_argument(k,type=Path)
    p.add_argument("width",type=int,choices=WIDTHS)
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    run(a.prior,a.previous,a.learned,a.root,a.width)

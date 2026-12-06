"""Verify identical 12-slot and zero-padded 24-slot banks on opened ECB targets."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

from prepare_transfer import new_docs
from probe import numpy_data
from score_capacity import score_panel


def check(base,regime,port):
    old=regime/"transfer"
    reg=json.loads((old/"landmark-receipt.json").read_text())["domains"]["ecb"]
    tape=numpy_data(old/"ecb.npz",reg["input_sha256"])
    wide={**tape,**{k:np.pad(tape[k],((0,0),(0,0),(0,12))) for k in ("value","second","age","depth")}}
    receipt=json.loads((old/"capture-ecb.json").read_text())
    z=numpy_data(old/"capture-ecb.npz",receipt["sha256"])
    full={"cosine": np.pad(z["full"][...,1:],((0,0),(0,12),(0,0))),
          "row":z["row"],"step":z["step"],"mask":np.pad(z["mask"],((0,0),(0,12)))}
    raw=json.loads((old/"local-ecb.json").read_text())
    p=np.exp(numpy_data(old/"local-ecb.npz",raw["sha256"])["logp"].astype(np.float64))
    d=base/"subword-occurrence-write/model"
    tok=Tokenizer.from_file(str(d/"tokenizer.json"))
    emb=load_file(d/"model.safetensors")["transformer.wte.weight"]
    roster=json.loads((old/"roster.json").read_text())
    text=new_docs(old/"raw",tok,roster,"ecb")
    fit=json.loads((regime/"fit-lock.json").read_text())
    native=json.loads((port/"neo-fit-lock.json").read_text())
    res,groups,stats=score_panel("ecb",{12:tape,24:wide},text,p,full,emb,np.ones(3),fit,native,"distil")
    for x in stats.values():
        assert x==stats["12_12"]
    rounding=max(abs(h[1]/h[0]) for x in groups.values() for h in x.values())
    assert rounding<=1e-14, rounding
    for x in res.values():
        for seed in x:
            lhs=x[seed]["ecb"]["arms"]
            rhs=res["12_12"][seed]["ecb"]["arms"]
            for k in lhs:
                np.testing.assert_allclose(lhs[k]["nll"],rhs[k]["nll"],atol=1e-13,rtol=0)
    print("All four cells match to floating-point tolerance on 12,288 opened targets with inactive added slots.")
    print(f"Maximum absolute average group log-likelihood delta: {rounding:.3g} nats per subword.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("regime",type=Path)
    p.add_argument("port",type=Path)
    a=p.parse_args()
    check(a.base,a.regime,a.port)

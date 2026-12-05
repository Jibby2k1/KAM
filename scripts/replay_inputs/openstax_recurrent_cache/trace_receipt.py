"""Record a median-variation development-window gate trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from fit import (cache_probs,cache_view,features,get,held_counts,train_rows,trace,
                 WIDTH,GATE_CAP)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    seed=881431
    seal=json.loads((a.root/f"seed-{seed}/seal.json").read_text())
    training=train_rows(get(a.root,"train")["windows"],seed)
    dev=get(a.root,"dev")
    count=seal["count"]
    prob=np.exp(held_counts(training,dev["windows"],count["order"],count["alpha_idx"]))
    tape=cache_view(dev,4096)
    params=seal["fits"]["count_long"]["parameters"]
    m,mass,has=cache_probs(tape,params)
    state=trace(prob,m,has).reshape(-1,WIDTH)
    variety=state.std(axis=1)
    pool=np.flatnonzero(has.reshape(-1,WIDTH).sum(axis=1)>=25)
    selected=int(sorted(pool,key=lambda i:(variety[i],i))[len(pool)//2])
    limits=slice(selected*WIDTH,(selected+1)*WIDTH)
    theta=seal["fits"]["recurrent"]["coefficients"]
    gates={}
    for key,reset in (("full",False),("reset",True)):
        x=features(tape,prob,m,mass,has,True,reset)[limits]
        gates[key]=(GATE_CAP*expit(x@theta)*has[limits]).tolist()
    result={"selection":"Median trace variation among dev windows with 25 or more available cache targets",
            "seed":seed,"fixed_gate":params[-1],"state":state[selected].tolist(),"gates":gates}
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")

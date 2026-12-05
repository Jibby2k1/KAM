"""Check frozen address restrictions at a common cutoff and without rejection."""
import argparse
import json
from pathlib import Path

import numpy as np

from binding_core import choose
from evaluate import read,summarize


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    split=np.load(a.root/"test.npz")
    seal=json.loads((a.root/"seal.json").read_text())
    w=np.array(seal["weights"]); cutoff=seal["cutoffs"]["joint"]
    selections={"all":np.ones(len(split["articles"]),bool),"enriched":split["enriched"]}
    output={}
    for arm in ("joint","oracle"):
        scores,addresses=read(split,w,arm)
        variants={"shared_cutoff":choose(scores,cutoff),"forced_choice":choose(scores,0)}
        for name,pred in variants.items():
            output[f"{arm}_{name}"]={k:summarize(split,pred,addresses,idx) for k,idx in selections.items()}
    a.out.write_text(json.dumps(output,sort_keys=True,indent=2)+"\n")

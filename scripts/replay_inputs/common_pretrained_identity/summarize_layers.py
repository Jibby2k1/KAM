"""Paired source intervals for the complete three-block physical crossover."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from adapt import PANELS,BLOCKS
from aggregate import paired
from summarize import unit_effect
from train import SEEDS,sha,write


def read(root,label,source):
    out=[]
    for s in SEEDS:
        p=root/f"seed-{s}"
        rec=json.loads((p/"layers.json").read_text())
        path=p/f"layers-{label}.npz"
        if rec["source"]!=source or rec["main_seal"]!=sha(p/"seal.json") or rec["domains"][label]["sha256"]!=sha(path):
            raise ValueError("layer capture not at frozen checkpoint")
        with np.load(path) as data:
            arrays=dict(data)
        if out:
            np.testing.assert_array_equal(arrays["groups"],out[0]["groups"])
        out.append(arrays)
    return out


def contributions(data):
    v=[data[f"subset_{mask}"].astype(np.float64) for mask in range(8)]
    result={}
    for i,block in enumerate(BLOCKS):
        b=1<<i
        terms=[]
        for mask in range(8):
            if not mask&b:
                cardinality=mask.bit_count()
                weight=math.factorial(cardinality)*math.factorial(2-cardinality)/6
                terms.append(weight*(v[mask|b]-v[mask]))
        result[f"block_{block}"]=np.sum(terms,axis=0)
        result[f"remove_{block}"]=v[7]-v[7^b]
        result[f"replace_{block}"]=data[f"replace_{block}"].astype(np.float64)-v[7]
    result["all_adapters"]=v[7]-v[0]
    np.testing.assert_allclose(sum(result[f"block_{b}"] for b in BLOCKS),result["all_adapters"],atol=1e-12,rtol=0)
    for mask in range(8):
        result[f"subset_{mask}"]=v[mask]-v[0]
    return result


def pool(sets):
    rows=[(a[0]["groups"],[contributions(d) for d in a]) for a in sets]
    names=tuple(rows[0][1][0])
    return {k:paired([unit_effect(g,np.ones(len(g),bool),[v[k] for v in each]) for g,each in rows])
            for k in names}


def main(root):
    source=sha(root/"held-source.json")
    readouts={d:read(root,d,source) for d in PANELS}
    out={k:pool([v]) for k,v in readouts.items()}
    out["nonfiction"]=pool([readouts["vanloon"],readouts["washington"]])
    write(root/"layer-summary.json",{"source":source,"panels":out,
                                   "receipts":{str(s):sha(root/f"seed-{s}/layers.json") for s in SEEDS}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    main(p.parse_args().root)

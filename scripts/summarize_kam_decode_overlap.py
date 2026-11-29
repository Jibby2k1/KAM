#!/usr/bin/env python3
"""Replay the fixed projected-state overlap bounds and report their tail."""
import argparse
from pathlib import Path

import numpy as np

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from prepare_kam_evidence_loss import read

PROTOCOL="kam-decode-only-support-overlap-v1"
METRICS=("probability_tv","read_error_l2","read_bound_l2")


def summarize(work):
    counts,hashes,layers=[],{},{}
    for group in range(2):
        path=work/f"decode-overlap-{group}.json"
        parent=work/f"decode-layer-attribution-{group}.json"
        found=read(path)
        previous=read(parent)["results"]["protected"]
        assert found["protocol"]==PROTOCOL and found["probe_group"]==group
        assert found["parent_sha256"]==digest(parent)
        assert found["results"]["vocabulary"]==previous["vocabulary"]
        hashes[path.stem]=digest(path)
        for layer in range(32):
            label=str(layer)
            row=found["results"]["layers"][label]
            original=previous["layers"][label]
            assert row["switched_head_tiles"]==sum(int(x[1]) for x in original["routes"])
            assert row["head_tiles"]==256 and row["rows"]==32*row["switched_head_tiles"]
            samples=np.asarray([row[k] for k in METRICS]).T
            assert samples.shape==(row["rows"],len(METRICS)) and np.isfinite(samples).all()
            assert ((samples[:,0]>=0) & (samples[:,0]<=1)).all()
            assert (samples[:,1]<=samples[:,2]+2e-10).all()
            counts.append((row["switched_head_tiles"],row["head_tiles"]))
            layers.setdefault(layer,[]).append(samples)
    together=np.concatenate([x for cells in layers.values() for x in cells])
    assert together.shape[0]==36928

    def stats(data):
        return {k:{"median":float(np.median(v)),"p95":float(np.quantile(v,.95)),"max":float(max(v))}
                for k,v in zip(METRICS,data.T,strict=True)} if len(data) else {}

    return {"protocol":PROTOCOL,"raw_sha256":hashes,"checked_rows":len(together),
        "bound_violations":0,"switched_head_tiles":sum(n for n,_ in counts),"head_tiles":sum(m for _,m in counts),
        "stats":stats(together),"by_layer":{str(layer):stats(np.concatenate(cells)) for layer,cells in layers.items()},
        "fraction_above":{str(t):float((together[:,0]>t).mean()) for t in (.1,.25,.5)},
        "max_bound_fraction":float(np.max(np.divide(together[:,1],together[:,2],
            out=np.zeros(len(together)),where=together[:,2]>0.))),
    }


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    write_json(a.output,summarize(a.work))

"""Prepare the four cosine interaction states on prior development roles."""
import argparse
import json
from pathlib import Path

import numpy as np

from prepare_dose import ARMS, layout, read, sha

PANELS=("dev","england","vanloon","washington")


def prepare(contextual, run):
    prior=contextual/"landmark-receipt.json"
    base=json.loads(prior.read_text())
    lock=json.loads((run/"LOCK.json").read_text())
    assert sha(run/"PROTOCOL.md")==lock["protocol"]
    assert sha(Path(__file__))==lock["prepare"] and sha(prior)==lock["opened_landmarks"]
    report={"protocol":lock["protocol"],"lock":sha(run/"LOCK.json"),"domains":{}}
    for i,name in enumerate(PANELS):
        p=contextual/f"landmarks-{name}.npz"
        a=read(p,base["domains"][name]["sha256"])
        spare="england" if name in ("dev","vanloon","washington") else "vanloon"
        other=read(contextual/f"landmarks-{spare}.npz",base["domains"][spare]["sha256"])
        donor=other["window"]
        donor=donor[donor[:,0]>=0]
        payload=layout(a,donor,np.random.default_rng(388803+i))
        assert tuple(payload["names"])==ARMS
        f=run/f"input-{name}.npz"
        np.savez_compressed(f,**payload)
        report["domains"][name]={"sha256":sha(f),"unique_prefixes":len(payload["tokens"]),"source":sha(p)}
    (run/"input-receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("run",type=Path)
    opt=p.parse_args()
    prepare(opt.previous,opt.run)

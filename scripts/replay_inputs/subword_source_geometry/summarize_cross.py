"""Host-paired subword crossover main effects and interaction."""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize import SEEDS, read, sha_file, statistics

ROLES=("native","book","fr")


def aggregate(root):
    n=root/"run"/"SEALED.json"
    t=root/"run"/"TRANSFER_SEAL.json"
    native,external=sha_file(n),sha_file(t)
    records=[read(root/"run"/f"cross-{s}.json") for s in SEEDS]
    assert all(r["native"]==native and r["transfer"]==external and r["seed"]==s for s,r in zip(SEEDS,records,strict=True))
    roles={}
    for role in ROLES:
        ids=tuple(records[0]["roles"][role]["groups"])
        names=records[0]["columns"]
        rows=np.array([[x["roles"][role]["groups"][i] for i in ids] for x in records])
        rng=np.random.default_rng(709453)
        sample=rng.integers(len(ids),size=(20000,len(ids)))
        seed_weights=rng.multinomial(3,[1/3]*3,size=len(sample)).T
        np.testing.assert_allclose(rows[:,:,1]+rows[:,:,2],rows[:,:,5],rtol=0,atol=1e-8)
        roles[role]={k:statistics(rows[:,:,0],rows[:,:,j],sample,seed_weights)
                     for j,k in enumerate(names) if k!="targets"}
    return dict(native=native,transfer=external,roles=roles)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(aggregate(a.root),indent=2,sort_keys=True,allow_nan=False)+"\n")

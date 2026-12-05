"""Independently enumerate actual field/tuple coverage in frozen source roles."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from panel import FAR, WIDTH, make, verify, digest

SEEDS=(881431,881449,881461)


def coverage(view,role):
    verify(view,role)
    worlds,labels,_,_,pos=view
    values=worlds[:,0,0,:]
    area=pos[:,0,:]
    x=np.take_along_axis(values,area-2,axis=1)
    y=np.take_along_axis(values,area-1,axis=1)
    tuples=set((int(a),int(b)) for a,b in zip(x.ravel(),y.ravel(),strict=True))
    assert set(np.unique(x))==set(range(24))
    assert set(np.unique(y))==set(range(24,48))
    assert (labels.sum(axis=-1)==1).all()
    rectangles={tuple(sorted(zip(r,s,strict=True))) for r,s in zip(x.tolist(),y.tolist(),strict=True)}
    max_changed=int(area.max())
    equal_tail=worlds.shape[-1]-max_changed-1
    return tuples,{"tables":len(x),"rectangles":len(rectangles),
                   "observed_field_symbols":[len(np.unique(x)),len(np.unique(y))],
                   "observed_conjunctive_keys":len(tuples),"confirmed_shared_tail":equal_tail,
                   "panel_sha256":digest(view)}


def run(out):
    assignments={"dev":make(np.random.default_rng(182273),256,WIDTH,"dev",True)}
    for i,w in enumerate((WIDTH,FAR)):
        assignments[f"test_{w}"]=make(np.random.default_rng(812787+i),512,w,"test",True)
    for seed in SEEDS:
        assignments[f"train_{seed}"]=make(np.random.default_rng(seed+35000),4096*32,WIDTH,"train")
    data={}
    by_role={}
    for name,examples in assignments.items():
        role=name.split("_",1)[0]
        coords, stats=coverage(examples,role)
        by_role.setdefault(role,set()).update(coords)
        data[name]=stats
    roles=sorted(by_role)
    overlaps={f"{a}__{b}":len(by_role[a]&by_role[b]) for i,a in enumerate(roles) for b in roles[i+1:]}
    assert not any(overlaps.values())
    out.write_text(json.dumps({"panels":data,"between_role_key_overlaps":overlaps},sort_keys=True)+"\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    run(p.parse_args().out)

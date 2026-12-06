"""Opened analysis: exact oracle gain when a score can use only a short signature."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_gate import ETA, G, readings, tape_distribution
from probe import numpy_data, sha
from score_fresh import PANELS

WIDTHS=(0,1,2,4,6,8,16,32)
CAP=2.


def bounded_mass(total, matching):
    fractions=matching/total
    rank=np.argsort(-fractions)
    limit=np.exp(2*CAP)-1
    numerator=matching.sum()+limit*np.r_[0.,np.cumsum(matching[rank])]
    denominator=total.sum()+limit*np.r_[0.,np.cumsum(total[rank])]
    return float(np.max(numerator/denominator))


def fixture():
    rng=np.random.default_rng(602144)
    for n in range(1,8):
        corners=((np.arange(2**n)[:,None] >> np.arange(n)) & 1).astype(bool)
        multipliers=np.where(corners,np.exp(CAP),np.exp(-CAP))
        for _ in range(12):
            mass=rng.uniform(.001,4.,n)
            yes=rng.uniform(0.,1.,n)*mass
            brute=np.max((multipliers@yes)/(multipliers@mass))
            np.testing.assert_allclose(bounded_mass(mass,yes),brute,atol=1e-13,rtol=0)


def study(path):
    manifest=json.loads((path/"landmark-receipt.json").read_text())
    outputs={}
    for name in PANELS:
        spec=manifest["domains"][name]
        captured=json.loads((path/f"local-{name}.json").read_text())
        tape=numpy_data(path/f"{name}.npz",spec["input_sha256"])
        landmark=numpy_data(path/f"landmarks-{name}.npz",spec["sha256"])
        local=np.exp(numpy_data(path/f"local-{name}.npz",captured["sha256"])["logp"].astype(np.float64))
        mask=landmark["candidate"]
        row,step=(landmark[k] for k in ("row","step"))
        sections=np.split(landmark["keys"],np.cumsum(mask.sum(-1))[:-1])
        depth=tape["depth"][row,step-1]
        age=tape["age"][row,step-1]
        right=tape["second"][row,step-1]==tape["windows"][row,step+65,None]
        info=tape_distribution(tape)
        fresh,hard,_,gate=readings(local,local,info,G[0],ETA[0])
        base=(1-gate[row,step])*fresh[row,step]
        best=np.empty((len(row),len(WIDTHS)))
        unlimited=np.empty_like(best)
        for i,(active,occurrences) in enumerate(zip(mask,sections)):
            weights=np.exp(.75*depth[i,active]-.40*np.log1p(age[i,active]/8.))
            labels=right[i,active]
            prefixes=landmark["window"][occurrences]
            for j,k in enumerate(WIDTHS):
                if k==0:
                    counts=np.zeros(len(weights),dtype=int)
                else:
                    _,counts=np.unique(prefixes[:,-k:],axis=0,return_inverse=True)
                total=np.bincount(counts,weights=weights)
                match=np.bincount(counts,weights=weights*labels)
                best[i,j]=bounded_mass(total,match)
                unlimited[i,j]=np.max(match/total)
        np.testing.assert_allclose(best[:,0],info["hard"][row,step],atol=1e-12,rtol=0)
        assert (np.diff(best,axis=1)>=-1e-13).all()
        assert (np.diff(unlimited,axis=1)>=-1e-13).all()
        p=base[:,None]+gate[row,step,None]*best
        q=base[:,None]+gate[row,step,None]*unlimited
        outputs[name]={"targets":int(local.size),"ambiguous":len(row),
            "bounded_gain":(np.log(p/hard[row,step,None]).sum(0)/local.size).tolist(),
            "unbounded_gain":(np.log(q/hard[row,step,None]).sum(0)/local.size).tolist()}
    return {"source_lock":sha(path/"landmark-receipt.json"),"widths":list(WIDTHS),"residual_cap":CAP,"panels":outputs}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("out",type=Path)
    a=cli.parse_args()
    fixture()
    a.out.write_text(json.dumps(study(a.run),indent=2,sort_keys=True)+"\n")

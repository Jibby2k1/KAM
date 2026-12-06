"""Read sealed reliability fits and compare against fixed and oracle endpoints."""
import argparse
from pathlib import Path

import numpy as np

from guard import repair, verify_vote
from held import snapshot
from native_tape import sha, write
from router import FLOOR, endpoints, probabilities, weight
from score import means
from signed import SEEDS, read
from verifier import load

LABELS = ("wiki","crec","book","fr")


def seal(record, prior, utility, root):
    original = record/"run"/"SEAL.json"
    old = prior/"run"/"SEAL.json"
    locked = read(original)
    assert locked["prior"] == sha(old)
    aug = root/"augmented"/"augmented-features.json"
    opened = record/"features"/"opened-features.json"
    held = utility/"transfer"/"features"/"transfer-features.json"
    new_seal = utility/"transfer"/"TRANSFER_SEAL.json"
    assert sha(held) == read(new_seal)["features"]
    assert sha(opened) == locked["features"]["opened"]
    assert read(aug)["source"] == read(opened)["source"]
    assert set(read(aug)["roles"]) == {"wiki-3","crec-3"}
    committed = {}
    fit = {}
    for seed in SEEDS:
        u = utility/f"utility-{seed}.json"
        a = record/"run"/f"fit-{seed}.json"
        fit_path = root/"run"/f"router-{seed}.json"
        assert sha(u)==read(new_seal)["fits"][u.name] and sha(a)==locked["fits"][a.name]
        learned = read(fit_path)
        assert (learned["seed"], learned["utility"], learned["dev"])==(seed,sha(u),locked["features"]["dev"])
        committed[fit_path.name] = sha(fit_path)
        weights = [snapshot(prior,read(old),seed,k) for k in ("preserve","free")]
        fit[seed] = (weights,read(a)["controllers"]["source"],read(u)["controllers"],learned)
    return dict(fits=committed,score=sha(Path(__file__)),protocol=sha(root/"PROTOCOL.md"),
                prior=sha(old),record=sha(original),augmented=sha(aug),
                opened=sha(opened),transfer=sha(new_seal)),fit


def observations(data,r):
    (old,free),authentic,utility,fit = r
    p = endpoints(data,old,free,utility)
    n=len(data["p"])
    fixed_alpha = float(fit["fixed_alpha"])
    gates = {"unverified":np.zeros(n),"utility":np.ones(n),"static":np.full(n,fixed_alpha)}
    gates.update({m:weight(data,p,m,s) for m,s in fit["models"].items()})
    all_p = {k:probabilities(data,p,v) for k,v in gates.items()}
    co = np.asarray(authentic["coefficients"])
    w = verify_vote(data,p[0],co,authentic["selected"])
    all_p["authenticity"] = repair(data,w,p[2],p[3],FLOOR)
    assert max(float((-np.log(q["minimum"])).max()) for q in all_p.values())<=.150000001
    nll = {k:-np.log(x["repair"]) for k,x in all_p.items()}
    nll["oracle"] = np.minimum(nll["unverified"],nll["utility"])
    delta = {k:nll["static"]-v for k,v in nll.items()}
    delta["source_over_query"] = nll["query"]-nll["source"]
    delta["source_over_utility"] = nll["utility"]-nll["source"]
    delta.update({f"gate_{k}":v for k,v in gates.items() if k in ("source","query")})
    return delta


def aggregate(records,docs,seed=500613):
    ids, groups=np.unique(docs,return_inverse=True)
    bootstrap=np.random.default_rng(seed).integers(len(ids),size=(20000,len(ids)))
    count=np.broadcast_to(np.bincount(groups)[None,:],(len(SEEDS),len(ids)))
    return {k:means(np.array([np.bincount(groups,weights=x[k]) for x in records]),count,bootstrap)
            for k in records[0]}


def audit(record,utility,root,params,receipt):
    fit = {}
    for label in LABELS:
        if label in ("wiki","crec"):
            native=load(record/"features","opened",f"{label}-0")
            stress=load(root/"augmented","augmented",f"{label}-3")
        else:
            f=utility/"transfer"/"features"
            native=load(f,"transfer",f"{label}-0")
            stress=load(f,"transfer",f"{label}-3")
        for field in ("p","docs","far","valid"):
            np.testing.assert_array_equal(native[field],stress[field])
        np.testing.assert_array_equal(native["values"][~native["far"]],stress["values"][~stress["far"]])
        scores=[[observations(d,params[s]) for s in SEEDS] for d in (native,stress)]
        mixed=[{k:(a[k]+b[k])*.5 for k in a} for a,b in zip(*scores,strict=True)]
        native_result,stress_result,mixed_result=[aggregate(d,native["docs"]) for d in (*scores,mixed)]
        v=mixed_result["source"]
        fit[label]=dict(native=native_result,stress=stress_result,mixed=mixed_result,
             gate_pass=v["mean"]>=.001 and v["ci"][0]>0,
             native_preserved=native_result["source_over_utility"]["mean"]>=-.002)
    proceed=sum(x["gate_pass"] for x in fit.values())>=3 and all(x["native_preserved"] for x in fit.values())
    write(root/"run"/"result.json",dict(seal=sha(receipt),cohorts=fit,advance=proceed))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("seal","score"))
    for label in ("record","prior","utility","root"):
        p.add_argument(label,type=Path)
    a=p.parse_args()
    committed,fit = seal(a.record,a.prior,a.utility,a.root)
    out=a.root/"run"/"SEALED.json"
    if a.phase=="seal":
        assert not out.exists()
        write(out,committed)
    else:
        assert read(out)==committed
        audit(a.record,a.utility,a.root,fit,out)

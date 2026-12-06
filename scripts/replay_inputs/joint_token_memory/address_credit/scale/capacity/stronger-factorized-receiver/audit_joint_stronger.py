"""Independently verify held counts, pairing, additive terms and decision."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SEEDS=(220517,220531,220549)
ROLES={"web":(512,65536),"policy":(12,12288)}
CONTROLS=("mixture","native","lexical","adapter_only","full")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def run(root):
    report=read(root/"STRONGER_JOINT_RESULTS.json")
    seal=root/"STRONGER_JOINT_SEAL.json"
    fixed=read(seal)
    assert report["seal"]==digest(seal)
    assert fixed["protocol"]==digest(root/"STRONGER_JOINT.md")
    assert report["code"]==digest(root/"summarize_joint_stronger.py")
    bank=root/"fresh"/"bank"/"receipt.json"
    tape=root/"fresh"/"tape"/"receipt.json"
    br,tr=read(bank),read(tape)
    assert fixed["tape"]==br["tape"]==digest(tape)
    assert fixed["bank"]==digest(bank)
    assert report["minimum"]==.003 and report["groups_and_seeds_draws"]==10000
    passes=[]
    checks=0
    for role,(g,n) in ROLES.items():
        receipts=[read(root/"fresh"/"scores"/f"{role}-{s}.json") for s in SEEDS]
        for seed,x in zip(SEEDS,receipts,strict=True):
            assert (x["role"],x["seed"],x["seal"])==(role,seed,digest(seal))
            assert x["code"]==digest(root/"score_joint_stronger.py")
            assert x["tape"]==tr["roles"][role]["sha256"]
            assert x["bank"]==br["roles"][role]["hash"]
        vectors=[r["scores"] for r in receipts]
        ids=sorted(vectors[0])
        assert len(ids)==g and all(set(v)==set(ids) for v in vectors)
        count=np.array([vectors[0][item]["n"] for item in ids])
        assert count.sum()==n
        for table in vectors:
            assert [table[k]["n"] for k in ids]==count.tolist()
        p=report["panels"][role]
        assert (p["groups"],p["targets"])==(g,n)
        rng=np.random.default_rng(238735)
        gw=rng.multinomial(g,[1/g]*g,size=10000)
        sw=rng.multinomial(3,[1/3]*3,size=10000)
        denom=np.einsum("dg,g->d",gw,count)*3
        for a in ("factorized",*CONTROLS):
            data=[v[a] for d in vectors for v in d.values()]
            mean=math.fsum(data)/(3*n)
            np.testing.assert_allclose([mean,math.exp(mean)],
                                       [p["arms"][a]["nll"],p["arms"][a]["ppl"]],rtol=1e-12)
            checks+=2
            if a in ("factorized","mixture"):
                by_event=math.fsum(v[f"{a}_event"] for d in vectors for v in d.values())/(3*n)
                by_cond=math.fsum(v[f"{a}_conditional"] for d in vectors for v in d.values())/(3*n)
                np.testing.assert_allclose([by_event,by_cond,by_event+by_cond],
                    [p["arms"][a]["event"],p["arms"][a]["conditional"],mean],rtol=1e-12)
                checks+=3
        for c in CONTROLS:
            paired=np.asarray([[d[i][c]-d[i]["factorized"] for i in ids] for d in vectors])
            seed_gain=np.sum(paired,axis=1)/n
            count_weighted=np.einsum("dg,sg,ds->d",gw,paired,sw,optimize=True)/denom
            interval=np.percentile(count_weighted,[2.5,97.5])
            out=p["factorized_vs"][c]
            np.testing.assert_allclose(seed_gain,out["seed_gains"],rtol=0,atol=1e-12)
            np.testing.assert_allclose(interval,out["interval"],rtol=0,atol=1e-12)
            np.testing.assert_allclose(seed_gain.mean(),out["gain"],rtol=0,atol=1e-12)
            ok=bool(seed_gain.mean()>=.003 and interval[0]>0)
            assert out["passes"] is ok
            if c in ("mixture","native"):
                passes.append(ok)
            checks+=6
    assert report["passes"] is all(passes)
    print(f"Verified {checks} scalar checks, all cohort and score digests, and the held decision.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

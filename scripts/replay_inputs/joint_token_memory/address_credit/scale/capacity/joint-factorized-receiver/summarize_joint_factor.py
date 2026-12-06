"""Aggregate the prespecified final continuation contrasts."""
import argparse
import math
from pathlib import Path

import numpy as np

from fit_address import SEEDS,read,sha,write

ARMS=("factorized","mixture","origin")
MIN_GAIN=.003
DRAWS=10000


def summarize(receipts):
    groups=sorted(receipts[0]["scores"]["factorized"])
    d=receipts[0]
    for r in receipts:
        assert len(groups)==r["groups"]==d["groups"] and r["targets"]==d["targets"]
        assert all(set(group)==set(groups) for group in r["scores"].values())
    n=np.array([d["scores"]["factorized"][k]["n"] for k in groups])
    assert n.sum()==d["targets"]

    def array(arm,key):
        return np.array([[r["scores"][arm][g][key] for r in receipts] for g in groups])

    for arm in ARMS:
        assert np.array_equal(array(arm,"n"),np.repeat(n[:,None],len(receipts),axis=1))
        np.testing.assert_allclose(array(arm,"nll"),array(arm,"membership")+array(arm,"conditional"),
                                   rtol=0,atol=1e-8)
    rng=np.random.default_rng(793731)
    w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),DRAWS).astype(float)
    z=rng.multinomial(len(receipts),np.full(len(receipts),1/len(receipts)),DRAWS)
    denom=(w@n)*len(receipts)

    def paired(left,right,key):
        dif=array(right,key)-array(left,key)
        values=dif.sum(0)/n.sum()
        interval=np.quantile(((w@dif)*z).sum(1)/denom,[.025,.975]).tolist()
        mean=float(values.mean())
        return dict(gain=mean,interval=interval,seed_gains=values.tolist(),
                    passes=mean>=MIN_GAIN and interval[0]>0)

    arms={}
    for arm in ARMS:
        vals={k:float(array(arm,k).mean(1).sum()/n.sum()) for k in
              ("nll","membership","conditional","body","hit","eligible","recovered")}
        arms[arm]=vals | dict(ppl=math.exp(vals["nll"]),
                              eligible_recovery=vals["recovered"]/vals["eligible"])
    if all("wide_reference" in receipt["scores"] for receipt in receipts):
        assert np.array_equal(array("wide_reference","n"),np.repeat(n[:,None],len(receipts),axis=1))
        wide=float(array("wide_reference","nll").mean(1).sum()/n.sum())
        arms["wide_reference"]=dict(nll=wide,ppl=math.exp(wide))
    contrasts={f"{a} vs {b}":{k:paired(a,b,k) for k in ("nll","membership","conditional")}
               for a,b in (("factorized","mixture"),("factorized","origin"),("mixture","origin"))}
    return dict(arms=arms,contrasts=contrasts,groups=d["groups"],targets=d["targets"])


def run(root):
    dir=root/"joint_holdout"
    protocol=sha(root/"JOINT_FACTOR_PROTOCOL.md")
    seal=sha(root/"JOINT_TRAIN_SEAL.json")
    result={}
    for role,counts in {"web":(512,65536),"policy":(12,12288)}.items():
        result[role]={}
        for width in (192,288):
            rows=[]
            for seed in SEEDS:
                path=dir/"scores"/f"{role}-{width}-{seed}.json"
                r=read(path)
                assert (r["role"],r["width"],r["seed"])==(role,width,seed)
                assert (r["groups"],r["targets"])==counts and r["seal"]==seal
                assert r["tape"]==sha(dir/"tape"/f"{role}.npz") and r["bank"]==sha(dir/"bank"/f"{role}.npy")
                assert r["scoring"]==sha(root/"score_joint_factor.py")
                rows.append(r)
            result[role][str(width)]=summarize(rows)
    primary=all(panel["contrasts"]["factorized vs mixture"]["nll"]["passes"]
                for x in result.values() for panel in x.values())
    out=root/"JOINT_FACTOR_RESULTS.json"
    assert not out.exists()
    write(out,dict(panels=result,minimum_gain=MIN_GAIN,bootstrap=DRAWS,passes=primary,
                   train_seal=seal,protocol=protocol,aggregate=sha(Path(__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)

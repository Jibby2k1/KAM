"""Evaluate the registered decision on paired held source groups and seeds."""
import argparse
import math
from pathlib import Path

import numpy as np

from fit_stronger import SEEDS, read, sha, write

ROLES = {"web":(512,65536),"policy":(12,12288)}
CONTROLS = ("mixture","native","lexical","adapter_only","full")
MIN_GAIN = .003
DRAWS = 10000


def aggregate(root):
    lock=root/"STRONGER_JOINT_SEAL.json"
    fixed=read(lock)
    assert fixed["protocol"]==sha(root/"STRONGER_JOINT.md")
    fresh=root/"fresh"
    tape,bank=fresh/"tape",fresh/"bank"
    tr,br=read(tape/"receipt.json"),read(bank/"receipt.json")
    assert fixed["tape"]==sha(tape/"receipt.json")==br["tape"]
    assert fixed["bank"]==sha(bank/"receipt.json")
    panels={}
    for role,(groups,targets) in ROLES.items():
        rows=[]
        for seed in SEEDS:
            row=read(fresh/"scores"/f"{role}-{seed}.json")
            assert (row["role"],row["seed"],row["seal"])==(role,seed,sha(lock))
            assert row["code"]==sha(root/"score_joint_stronger.py")
            assert row["tape"]==tr["roles"][role]["sha256"] and row["bank"]==br["roles"][role]["hash"]
            rows.append(row["scores"])
        ids=sorted(rows[0])
        assert len(ids)==groups and all(row.keys()==rows[0].keys() for row in rows)
        def matrix(name):
            return np.array([[r[k][name] for r in rows] for k in ids])
        counts=matrix("n")
        n=counts[:,0]
        assert np.array_equal(counts,np.repeat(n[:,None],len(SEEDS),axis=1)) and n.sum()==targets
        arms={}
        for arm in ("factorized",*CONTROLS):
            loss=matrix(arm)
            avg=float(loss.mean(1).sum()/targets)
            arms[arm]=dict(nll=avg,ppl=math.exp(avg))
            if arm in ("factorized","mixture"):
                assert bool((matrix(f"{arm}_recovered")<=matrix("eligible")).all())
                np.testing.assert_allclose(loss,matrix(f"{arm}_event")+matrix(f"{arm}_conditional"),atol=1e-8,rtol=0)
                arms[arm].update({k:float(matrix(f"{arm}_{k}").mean(1).sum()/targets)
                                  for k in ("event","conditional","hit")})
                arms[arm]["eligible_recovery"]=float(matrix(f"{arm}_recovered").sum()/matrix("eligible").sum())
        random=np.random.default_rng(238735)
        g=random.multinomial(groups,np.full(groups,1/groups),size=DRAWS)
        s=random.multinomial(len(SEEDS),np.full(len(SEEDS),1/len(SEEDS)),size=DRAWS)
        denom=(g@n)*len(SEEDS)
        def paired(name):
            diff=matrix(name)-matrix("factorized")
            val=diff.sum(0)/targets
            mean=float(val.mean())
            ci=np.quantile(((g@diff)*s).sum(1)/denom,[.025,.975]).tolist()
            return dict(gain=mean,interval=ci,seed_gains=val.tolist(),passes=bool(mean>=MIN_GAIN and ci[0]>0))
        comparisons={a:paired(a) for a in CONTROLS}
        panels[role]=dict(targets=targets,groups=groups,eligible=int(matrix("eligible").mean(1).sum()),
                          arms=arms,factorized_vs=comparisons)
    decision=all(panel["factorized_vs"][ref]["passes"] for panel in panels.values() for ref in ("mixture","native"))
    write(root/"STRONGER_JOINT_RESULTS.json",dict(panels=panels,passes=decision,minimum=MIN_GAIN,
          groups_and_seeds_draws=DRAWS,seal=sha(lock),code=sha(Path(__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    aggregate(p.parse_args().root)

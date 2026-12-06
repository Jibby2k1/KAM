"""Check original untouched outcomes, paired item deltas and seed-resampled intervals."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SEEDS=(220517,220531,220549)
ARMS=("native","factorized","mixture","adapter_only")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(root):
    report=read(root/"STRONGER_CLASSIC_ADAPTED_RESULTS.json")
    seal=root/"STRONGER_CLASSIC_SEAL.json"
    fixed=read(seal)
    assert report["seal"]==sha(seal)
    assert report["code"]==sha(root/"summarize_adapted_classic.py")
    assert report["draws"]==10000
    checks=0
    for task in ("lambada","hellaswag","arc_easy"):
        baseline=root/"classic"/f"{task}.json"
        assert fixed["native"][task]==sha(baseline)
        control=read(baseline)["cases"]["short"]["scores"]
        ids=sorted(control)
        assert len(ids)==512
        outcomes=[]
        for seed in SEEDS:
            res=read(root/"classic_adapted"/f"{task}-{seed}.json")
            assert res["seed"]==seed and res["task"]==task and res["seal"]==sha(seal)
            assert res["code"]==sha(root/"score_adapted_classic.py")
            assert set(res["arms"])==set(ARMS)
            assert all(set(x)==set(control) for x in res["arms"].values())
            outcomes.append(res["arms"])
        rng=np.random.default_rng(208089)
        b=rng.multinomial(512,[1/512]*512,size=10000)
        s=rng.multinomial(3,[1/3]*3,size=10000)
        assert report["tasks"][task]["items"]==512
        names=("exact_greedy",) if task=="lambada" else ("sum_choice","char_choice")
        assert set(report["tasks"][task]["metrics"])==set(names)
        for key in names:
            panel=report["tasks"][task]["metrics"][key]
            matrices={}
            for arm in ARMS:
                a=np.asarray([[v[arm][i][key] for i in ids] for v in outcomes],dtype=int)
                assert np.isin(a,[0,1]).all()
                matrices[arm]=a
                count=np.sum(a,axis=1)
                assert count.tolist()==panel["scores"][arm]["counts"]
                assert float(count.sum()/1536)==panel["scores"][arm]["accuracy"]
                checks+=4
            expected=np.array([control[k][key] for k in ids],dtype=int)
            assert np.array_equal(matrices["native"],np.tile(expected,(3,1)))
            for label,v in panel["contrasts"].items():
                a,o=label.split("_vs_")
                diff=matrices[a]-matrices[o]
                points=100*diff.sum(1)/512
                sampled=100*np.einsum("di,si,ds->d",b,diff,s,optimize=True)/(512*3)
                limits=np.percentile(sampled,[2.5,97.5])
                np.testing.assert_allclose(points,v["seed_gain_pp"],atol=1e-12,rtol=0)
                np.testing.assert_allclose(points.mean(),v["gain_pp"],atol=1e-12,rtol=0)
                np.testing.assert_allclose(limits,v["interval_pp"],atol=1e-12,rtol=0)
                checks+=6
    print(f"Verified {checks} numeric fields and all nine classic receipts against untouched item decisions.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))

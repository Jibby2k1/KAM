"""Verify within-regime cached parity and separate it from cross-regime routing."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

REGIMES=("bf16-default","bf16-math","fp32-math")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(root,receipt,prior):
    data=json.loads(receipt.read_text())
    base=json.loads(prior.read_text())
    assert data["commission"]==sha(prior)
    assert data["checkpoint"]==base["checkpoint"] and data["source"]==base["source"]
    assert data["code"]==sha(root/"diagnose_crpt_stream_precision.py")
    assert data["protocol"]==sha(root/"CRPT_STREAM_PRECISION.md")
    rows=data["results"]
    assert set(rows)==set(REGIMES)
    reports=[r["report"] for r in rows[REGIMES[0]]]
    assert len(reports)==len(set(reports))==2
    summary={}
    for name in REGIMES:
        cohort=rows[name]
        assert [r["report"] for r in cohort]==reports
        errors=[]
        total=cached=dense=same=cross=0
        for row,baseline in zip(cohort,rows[REGIMES[0]]):
            assert all(len(row[k])==128 for k in ("dense_loss","cached_loss","dense_actions","cached_actions"))
            assert all(0<=x<6 for k in ("dense_actions","cached_actions") for x in row[k])
            assert len(row["errors"])==256 and all(0<=x and isfinite(x) for x in row["errors"])
            assert all(isfinite(x) for k in ("dense_loss","cached_loss") for x in row[k])
            count=sum(a==b for a,b in zip(row["dense_actions"],row["cached_actions"]))
            assert row["agree"]==count
            total+=128
            same+=count
            cached+=sum(row["cached_loss"])
            dense+=sum(row["dense_loss"])
            errors.extend(row["errors"])
            cross+=sum(a==b for a,b in zip(row["dense_actions"],baseline["dense_actions"]))
        errors.sort()
        gap=(cached-dense)/total
        summary[name]=dict(agreement=same/total,identical_actions=same,total=total,
            mean_error=sum(errors)/len(errors),p95_error=errors[int(.95*(len(errors)-1))],
            max_error=errors[-1],gap_cached_minus_dense=gap,dense_nll=dense/total,
            cached_nll=cached/total,agreement_dense_vs_default=cross/total,
            passed=same/total>=.95 and abs(gap)<=.02)
    return dict(checkpoint=data["checkpoint"],source=data["source"],commission=data["commission"],
                protocol=data["protocol"],code=data["code"],receipt=sha(receipt),
                reports=len(reports),tokens=256,results=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","receipt","prior","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.receipt,a.prior),indent=2,sort_keys=True)+"\n")

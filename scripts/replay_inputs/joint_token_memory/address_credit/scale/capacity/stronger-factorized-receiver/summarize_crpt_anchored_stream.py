"""Check cached parity, token work, latency and memory on four trace windows."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(root,receipt):
    data=json.loads(receipt.read_text())
    assert data["code"]==sha(root/"trace_crpt_anchored_stream.py")
    assert data["protocol"]==sha(root/"CRPT_ANCHORED_STREAM.md")
    rows=data["records"]
    assert len(rows)==len({x["report"] for x in rows})==4
    total=512
    stable=0
    loss_gap=0.
    errors=[]
    workloads={}
    for name in ("live","recency"):
        workers=[r[name] for r in rows]
        workloads[name]={k:sum(r[k] for r in workers) for k in ("input_positions","calls",
                         "warm_positions","catchup_positions","seconds")}
        workloads[name]["peak_mib"]=max(r["cache_bytes"] for r in workers)/(2**20)
        workloads[name]["nll"]=sum(sum(r["loss"]) for r in workers)/total
        for row in workers:
            assert len(row["actions"])==len(row["loss"])==len(row["observed"])==128
            assert all(map(isfinite,row["loss"]))
            assert row["calls"]==(256 if name=="live" else 128)
            assert len(row["probes"])==(128 if name=="live" else 0)
            assert len(row["observed"][0])==(2 if name=="live" else 1)
            assert row["input_positions"]>=row["warm_positions"]+row["catchup_positions"]
    for row in rows:
        theory=row["expected_actions"]
        live=row["live"]
        assert len(row["observation_error"])==256 and len(theory)==len(row["expected"])==128
        same=sum(a==b for a,b in zip(theory,live["actions"]))
        assert row["same_actions"]==same
        stable+=same
        loss_gap+=sum(live["loss"])-sum(row["expected"])
        errors.extend(row["observation_error"])
    errors.sort()
    ratio=stable/total
    diff=loss_gap/total
    output=dict(source=data["source"],protocol=data["protocol"],code=data["code"],
                receipt=sha(receipt),device=data["device"],windows=len(rows),targets=total,
                passed=ratio>=.95 and abs(diff)<=.02,action_agreement=ratio,mean_loss_gap=diff,
                observation_error=dict(mean=sum(errors)/len(errors),maximum=errors[-1],
                p95=errors[int(.95*(len(errors)-1))]),work=workloads)
    output["latency_ratio"]=workloads["live"]["seconds"]/workloads["recency"]["seconds"]
    output["token_ratio"]=workloads["live"]["input_positions"]/workloads["recency"]["input_positions"]
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","receipt","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.receipt),indent=2,sort_keys=True)+"\n")

"""Audit and compare fixed and feedback policies at matched block budgets."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random

DRAWS=10000


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(root,result,prior):
    data=json.loads(result.read_text())
    reference=json.loads(prior.read_text())
    assert data["code"]==sha(root/"nasa_block_feedback.py")
    assert data["protocol"]==sha(root/"NASA_BLOCK_FEEDBACK.md")
    assert data["restoration"]==sha(prior) and data["source"]==reference["source"]
    assert data["groups"]==reference["groups"] and len(data["groups"])==5
    rows=data["reports"]
    assert len(rows)==12 and set(rows)==set(reference["reports"])
    assert all(row["n"]==512 and all(map(isfinite,row.values())) for row in rows.values())
    for host,row in rows.items():
        old=reference["reports"][host]
        for key in ("short","intact","wrong",*(f"{k}_{b}" for k in ("mean","oracle","lexical","dot")
                      for b in ("one","two"))):
            assert abs(row[key]-old[key])<1e-7
        assert abs(row["recent_one"]-old["restore_block_5"])<1e-7
        for b in ("one","two"):
            assert 0<=row[f"switch_{b}"]<=508
            for a in ("recent","feedback"):
                assert abs(row[f"first32_{a}_{b}"]+row[f"last96_{a}_{b}"]-row[f"{a}_{b}"])<1e-9
    groups=data["groups"]
    rng=random.Random(138497)
    draws=[rng.choices(range(len(groups)),k=len(groups)) for _ in range(DRAWS)]

    def packed(col):
        return [sum(rows[h][col] for h in group) for group in groups]

    def subtract(a,b):
        return [x-y for x,y in zip(a,b)]

    def sampled(arr):
        return [sum(arr[i] for i in sample) for sample in draws]

    positions=packed("n")
    intact=subtract(packed("wrong"),packed("intact"))
    sample_n=sampled(positions)
    sample_context=sampled(intact)

    def interval(vals):
        v=sorted(vals)
        return [v[249],v[9749]]

    def score(a,b,scale=1):
        delta=subtract(packed(a),packed(b))
        samples=sampled(delta)
        out=dict(gain=sum(delta)/(sum(positions)*scale),
                 interval=interval([x/(n*scale) for x,n in zip(samples,sample_n)]))
        if scale==1:
            assert min(sample_context)>0
            out.update(relative_to_intact=sum(delta)/sum(intact),
                       relative_interval=interval([x/n for x,n in zip(samples,sample_context)]))
        return out

    comparisons={}
    for size in ("one","two"):
        for policy in ("recent","feedback"):
            comparisons[f"{policy}_{size}"]=score("wrong",f"{policy}_{size}")
        for reference in ("lexical","recent","mean"):
            comparisons[f"feedback_{size}_vs_{reference}"]=score(f"{reference}_{size}",f"feedback_{size}")
        comparisons[f"lexical_{size}_vs_recent"]=score(f"recent_{size}",f"lexical_{size}")
        for key,scale in (("first32",.25),("last96",.75)):
            comparisons[f"feedback_{size}_vs_recent_{key}"]=score(
                f"{key}_recent_{size}",f"{key}_feedback_{size}",scale)
    return dict(
        source=data["source"], protocol=data["protocol"], code=data["code"], raw_receipt=sha(result),
        restoration=data["restoration"],reports=len(rows),groups=len(groups),targets=sum(positions),
        draws=DRAWS,comparisons=comparisons,switch={
            size:sum(packed(f"switch_{size}"))/(len(rows)*4*127) for size in ("one","two")},
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","receipt","prior","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.receipt,a.prior),indent=2,sort_keys=True)+"\n")

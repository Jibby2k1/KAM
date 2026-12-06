"""Aggregate the paired objective replay with held host intervals."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random

ARMS = ("level","paired","incorrect")
DRAWS = 10000


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def bootstrap(groups, numerators, denominators):
    by_host = {}
    for host,y,n in zip(groups,numerators,denominators):
        accum = by_host.setdefault(host,[0.,0])
        accum[0] += y
        accum[1] += n
    hosts = sorted(by_host)
    rng = random.Random(499343)
    ratios = []
    for _ in range(DRAWS):
        sampled = rng.choices(hosts,k=len(hosts))
        total = sum(by_host[h][1] for h in sampled)
        if total:
            ratios.append(sum(by_host[h][0] for h in sampled)/total)
    ratios.sort()
    return dict(gain=sum(numerators)/sum(denominators),
                interval=[ratios[int(q*(len(ratios)-1))] for q in (.025,.975)])


def summarize(root, receipt):
    data = json.loads(receipt.read_text())
    assert data["code"]==sha(root/"fit_paired_residual.py")
    assert data["protocol"]==sha(root/"PAIRED_RESIDUAL_TEACHER.md")
    assert data["training"]==65536 and data["targets"]==16384 and data["rank"]==32
    groups = data["groups"]
    assert len(groups)==128 and len(Counter(groups))==113
    levels = data["likelihood"]
    assert set(levels)=={"short/0.0","full/0.0",*(f"{k}/{d}" for k in ARMS for d in (.25,1.))}
    assert all(len(v)==128 and all(map(isfinite,v)) for v in levels.values())
    denom = [128]*128
    likelihood = {
        f"{base} minus paired/{dose}": bootstrap(
            groups,[x-y for x,y in zip(levels[base],levels[f"paired/{dose}"])],denom)
        for dose in (.25,1.) for base in ("short/0.0",f"level/{dose}",f"incorrect/{dose}")
    }
    interventions = {}
    for edit,v in data["paired"].items():
        active = v["responsive"]
        assert len(active)==128 and 0<sum(active)<=16384
        output = dict(responsive=sum(active), threshold=v["threshold"], scores={}, contrasts={})
        for arm in ARMS:
            assert all(len(x)==128 and all(map(isfinite,x)) for x in v[arm].values())
            output["scores"][arm] = dict(
                cosine=sum(v[arm]["cosine"])/sum(active),
                relative_length=sum(v[arm]["magnitude"])/sum(v["teacher_length"]),
                normalized_error=sum(v[arm]["error"])/sum(v["teacher_energy"]),
            )
        for baseline in ("level","incorrect"):
            delta = [x-y for x,y in zip(v["paired"]["cosine"],v[baseline]["cosine"])]
            output["contrasts"][f"paired minus {baseline}"] = bootstrap(groups,delta,active)
        interventions[edit] = output
    passed = all(v["interval"][0]>0 for v in interventions["rotate"]["contrasts"].values())
    passed = passed and likelihood["short/0.0 minus paired/0.25"]["interval"][0] > -.001
    metadata = {k:v for k,v in data.items() if k not in ("groups","paired","likelihood")}
    return dict(metadata, groups=len(set(groups)), draws=DRAWS, passed=passed,
                receipt_sha256=sha(receipt), comparisons=likelihood, interventions=interventions,
                nll={k:sum(v)/data["targets"] for k,v in levels.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("receipt",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.receipt),indent=2,sort_keys=True)+"\n")

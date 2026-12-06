"""Audit native restoration gains and bootstrap the connected donor groups."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random

DRAWS=10000


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def interval(values):
    ordered=sorted(values)
    return [ordered[int(q*(len(ordered)-1))] for q in (.025,.975)]


def summarize(root,path,source,prior):
    raw=json.loads(path.read_text())
    sealed=json.loads(source.read_text())
    reference=json.loads(prior.read_text())
    assert raw["code"]==sha(root/"nasa_block_restore.py")
    assert raw["protocol"]==sha(root/"NASA_BLOCK_RESTORE.md")
    assert raw["archive"]==sha(prior)
    assert raw["source"]==sha(source)==reference["source"]
    rows=raw["reports"]
    groups=raw["groups"]
    assert groups==reference["donor_components"]
    members=[name for group in groups for name in group]
    assert set(members)==set(rows)==set(sealed["reports"]) and len(members)==len(rows)==12
    assert all(row["n"]==512 and all(map(isfinite,row.values())) for row in rows.values())
    for name,row in rows.items():
        prior_row=reference["reports"][name]
        for before,after in (("short","short"),("full/intact","intact"),("full/other","wrong")):
            assert abs(prior_row[before]-row[after])<1e-7
        for n in ("one","two"):
            assert row[f"oracle_{n}_or_none"]<=min(row["wrong"],row[f"oracle_{n}"])+1e-9
            for ref in ("mean","lexical","dot"):
                assert row[f"oracle_{n}"]<=row[f"{ref}_{n}"]+1e-9
    contrasts={"intact":("wrong","intact")}
    for key in next(iter(rows.values())):
        if key.startswith(("mean_","oracle_","lexical_","dot_","restore_block_")) and not key.endswith("_interaction"):
            contrasts[key]=("wrong",key)
    for size in ("one","two"):
        for policy in ("lexical","dot","oracle"):
            contrasts[f"{policy}_{size}_vs_mean"]=(f"mean_{size}",f"{policy}_{size}")

    rng=random.Random(169951)
    draws=[rng.choices(range(len(groups)),k=len(groups)) for _ in range(DRAWS)]
    positions=[sum(rows[h]["n"] for h in g) for g in groups]
    denominators=[sum(positions[j] for j in draw) for draw in draws]
    intact=[sum(rows[h]["wrong"]-rows[h]["intact"] for h in g) for g in groups]
    possible=[sum(intact[j] for j in draw) for draw in draws]
    output={}
    for name,(a,b) in contrasts.items():
        group=[sum(rows[h][a]-rows[h][b] for h in g) for g in groups]
        sampled=[sum(group[j] for j in draw) for draw in draws]
        output[name]=dict(gain=sum(group)/sum(positions),
                          interval=interval([x/n for x,n in zip(sampled,denominators)]),
                          relative_to_intact=sum(group)/sum(intact),
                          relative_interval=interval([x/n for x,n in zip(sampled,possible) if n>0]))
    interactions={}
    for key in ("mean_two_block_interaction","dot_two_interaction","lexical_two_interaction"):
        totals=[sum(rows[h][key] for h in g) for g in groups]
        interactions[key]=dict(gain=sum(totals)/sum(positions),interval=interval([
            sum(totals[j] for j in draw)/n for draw,n in zip(draws,denominators)]))
    return dict(positions=sum(positions),reports=len(rows),donor_groups=len(groups),draws=DRAWS,
                code=raw["code"],protocol=raw["protocol"],source=raw["source"],
                prior=raw["archive"],receipt=sha(path),contrasts=output,interactions=interactions)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","receipt","source","prior","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.receipt,a.source,a.prior),indent=2,sort_keys=True)+"\n")

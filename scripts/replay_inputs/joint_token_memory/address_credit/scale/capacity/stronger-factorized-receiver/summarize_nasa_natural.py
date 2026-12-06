"""Audit, pair, and aggregate the publisher-disjoint reporting experiment."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random

DRAWS=10000


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def interval(rows,left,right,groups=None,denom="n"):
    if groups is None:
        groups=[[name] for name in sorted(rows)]
    values=[sum(rows[key][left]-rows[key][right] for key in group) for group in groups]
    counts=[sum(rows[key][denom] for key in group) for group in groups]
    rng=random.Random(723118)
    draws=[]
    for _ in range(DRAWS):
        sampled=rng.choices(range(len(groups)),k=len(groups))
        n=sum(counts[i] for i in sampled)
        if n:
            draws.append(sum(values[i] for i in sampled)/n)
    draws.sort()
    return dict(gain=sum(values)/sum(counts),units=len(groups),
                interval=[draws[int(q*(len(draws)-1))] for q in (.025,.975)])


def summarize(result,source,seal):
    actual=json.loads(result.read_text())
    spec=json.loads(source.read_text())
    lock=json.loads(seal.read_text())
    assert lock["source"]==actual["source"]==sha(source)
    assert lock["protocol"]==actual["protocol"] and lock["script"]==actual["code"]
    assert actual["seal"]==sha(seal)
    assert "archive_parity" in actual and len(actual["archive_parity"])==8
    rows=actual["reports"]
    assert set(rows)==set(spec["reports"]) and len(rows)==spec["groups"]>=12
    assert sum(row["n"] for row in rows.values())==spec["positions"]
    assert all(all(map(isfinite,row.values())) for row in rows.values())
    donor=actual["donor_components"]
    all_members=[name for group in donor for name in group]
    assert len(all_members)==len(rows) and set(all_members)==set(rows)
    assert all(len(group) in (2,3) for group in donor)
    assert all(len({spec["reports"][r]["published"][:4] for r in group})==1 for group in donor)
    n=spec["positions"]
    older=sum(row["remote_n"] for row in rows.values())
    energy=sum(row["oracle/weighted_energy"] for row in rows.values())
    nll={key:sum(row[key] for row in rows.values())/n for key in next(iter(rows.values()))
         if not (key.startswith("remote") or key.endswith(("cosine","weighted_energy","weighted_error")) or key=="n")}
    comparisons={}
    pairs={
        "full-over-short":("short","full/intact"),
        "full-over-other":("full/other","full/intact"),
        "full-over-same":("full/same","full/intact"),
        "oracle-over-short":("short","oracle/intact"),
        "paired-over-short":("short","paired/intact/0.25"),
        "paired-over-lexical":("lexical/intact","paired/intact/0.25"),
        "paired-over-other":("paired/other/0.25","paired/intact/0.25"),
        "paired-over-same":("paired/same/0.25","paired/intact/0.25"),
        "paired-over-level":("level/intact/0.25","paired/intact/0.25"),
        "paired-over-sham":("incorrect/intact/0.25","paired/intact/0.25"),
        "full-dose-paired-over-short":("short","paired/intact/1.0"),
    }
    for name,(a,b) in pairs.items():
        comparisons[name]=interval(rows,a,b,donor if name.endswith("-other") else None)
    if older:
        comparisons["remote-paired-over-short"]=interval(rows,"remote/short","remote/paired/intact/0.25",denom="remote_n")
        comparisons["remote-paired-over-lexical"]=interval(rows,"remote/lexical/intact","remote/paired/intact/0.25",denom="remote_n")
    positive=lambda keys: all(comparisons[k]["interval"][0]>0 for k in keys)
    return dict(
        source=actual["source"],protocol=actual["protocol"],score_code=actual["code"],
        raw_receipt=sha(result),draws=DRAWS,groups=len(rows),positions=n,nll=nll,
        source_checks=dict(overlap=spec["audit"],source_fallback=spec["fallback"]),
        older_only_positions=older,archive_parity=actual["archive_parity"],
        teacher_error={key:sum(row[f"{key}/weighted_error"] for row in rows.values())/energy
                       for key in ("level","paired","incorrect")},
        teacher_cosine={key:sum(row[f"{key}/cosine"] for row in rows.values())/n
                       for key in ("level","paired","incorrect")},
        native_passed=positive(("full-over-short","full-over-other")),
        transferred=positive(("paired-over-short","paired-over-lexical","paired-over-other")),
        comparisons=comparisons,
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("result","source","seal","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.result,a.source,a.seal),indent=2,sort_keys=True)+"\n")

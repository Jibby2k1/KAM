"""Audit the cross-collection replication of the matched reference."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from summarize_nasa_natural import interval

MODES=("anchor","delayed","periodic")
CONTROLS=("short","recent","lexical","full_feedback","one_probe")


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def summarize(root,result,source,previous,nasa):
    data=json.loads(result.read_text())
    spec=json.loads(source.read_text())
    prior=json.loads(previous.read_text())
    assert data["source"]==sha(source)==prior["source"]
    assert data["baseline"]==sha(previous) and data["anchor"]==sha(nasa)
    assert data["protocol"]==sha(root/"CRPT_ANCHORED_REPLICATION.md")
    assert data["code"]==sha(root/"score_crpt_anchored.py")
    rows=data["reports"]
    groups=data["groups"]
    assert groups==prior["groups"] and len(groups)==12
    assert len(rows)==len(spec["records"])==24
    assert set(rows)==set(spec["records"])==set(prior["reports"])
    assert sum(row["n"] for row in rows.values())==spec["targets"]==12288
    for host,row in rows.items():
        assert row["n"]==512 and all(map(isfinite,row.values()))
        for key in CONTROLS:
            assert abs(row[key]-prior["reports"][host][key])<1e-7
    effects={f"{mode} vs {control}":interval(rows,control,mode,groups)
             for mode in MODES for control in ("recent","lexical","one_probe","delayed","full_feedback")
             if mode!=control}
    def means(group_rows,keys):
        n=sum(row["n"] for row in group_rows.values())
        return {k:sum(row[k] for row in group_rows.values())/n for k in keys}
    halves={}
    for half in ("2026H1","2026H2"):
        selected=[g for g in groups if spec["records"][g[0]]["half"]==half]
        assert len(selected)==6
        group_rows={h:rows[h] for g in selected for h in g}
        halves[half]={a:interval(group_rows,a,"anchor",selected) for a in ("recent","delayed","one_probe")}
    return dict(source=data["source"],code=data["code"],protocol=data["protocol"],
                baseline=data["baseline"],nasa=data["anchor"],receipt=sha(result),
                targets=12288,reports=len(rows),donor_groups=len(groups),
                comparisons=effects,nll=means(rows,(*MODES,*CONTROLS)),halves=halves,
                passed=all(effects[f"anchor vs {k}"]["interval"][0]>0 for k in ("recent","delayed")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","result","source","previous","nasa","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(
        a.root,a.result,a.source,a.previous,a.nasa),indent=2,sort_keys=True)+"\n")

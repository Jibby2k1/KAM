"""Verify the dated report seal and aggregate fixed-policy comparisons."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from summarize_nasa_natural import interval

POLICIES=("full_feedback","observed","explore","one_probe")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(root,result,source,baseline):
    run=json.loads(result.read_text())
    spec=json.loads(source.read_text())
    assert run["source"]==sha(source)
    assert run["protocol"]==spec["protocol"]==sha(root/"CRPT_FEEDBACK_TRANSFER.md")
    assert run["baseline"]==sha(baseline)
    assert run["code"]==sha(root/"score_crpt_feedback.py")
    assert spec["code"]==sha(root/"prepare_crpt_feedback.py")
    rows=run["reports"]
    groups=run["groups"]
    all_members=[h for g in groups for h in g]
    assert len(rows)==24 and len(groups)==12 and len(all_members)==24
    assert set(all_members)==set(rows)==set(spec["records"])
    assert all(len(g)==2 and len({spec["records"][h]["half"] for h in g})==1 for g in groups)
    assert all(row["n"]==512 and all(map(isfinite,row.values())) for row in rows.values())
    assert sum(row["n"] for row in rows.values())==spec["targets"]==12288
    seeds=run["seeds"]
    assert seeds==[41071,41081,41093,41113,41117]
    for row in rows.values():
        assert abs(row["explore"]-sum(row[f"explore_{seed}"] for seed in seeds)/len(seeds))<1e-7
    n=spec["targets"]
    outcomes={a:sum(row[a] for row in rows.values())/n for a in (
        "short","intact","wrong","recent","lexical","mean","oracle",*POLICIES)}
    contrasts={f"{a} over {b}":interval(rows,b,a,groups) for a in POLICIES
               for b in ("recent","lexical","full_feedback") if a!=b}
    contrasts["native full over short"]=interval(rows,"short","intact")
    contrasts["native full over wrong"]=interval(rows,"wrong","intact",groups)
    before=outcomes["wrong"]-outcomes["intact"]
    assert before>0
    states={}
    for key in ("observed","one_probe",*(f"explore_{seed}" for seed in seeds)):
        states[key]=dict(visited=sum(row[f"{key}_actions"] for row in rows.values())/96,
                         switches=sum(row[f"{key}_switch"] for row in rows.values())/(96*127))
    by_half={}
    for half in ("2026H1","2026H2"):
        contained=[g for g in groups if spec["records"][g[0]]["half"]==half]
        assert len(contained)==6
        group_rows={key:rows[key] for g in contained for key in g}
        by_half[half]={a:interval(group_rows,"recent",a,contained) for a in POLICIES}
    return dict(
        source=run["source"], protocol=run["protocol"], code=run["code"], receipt=sha(result),
        publication_series="GovInfo House Committee Reports, 119th Congress",
        reports=len(rows),donor_groups=len(groups),targets=n,comparison=contrasts,nll=outcomes,
        states=states,by_half=by_half,audit=spec["audit"],
        recovered={a:(outcomes["wrong"]-outcomes[a])/before for a in ("recent","lexical",*POLICIES)},
        passed=[a for a in POLICIES if contrasts[f"{a} over recent"]["interval"][0]>0],
    )


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","result","source","baseline","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.result,a.source,a.baseline),indent=2,sort_keys=True)+"\n")

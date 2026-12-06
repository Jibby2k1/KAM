"""Audit the simultaneous-anchor variants with connected-group uncertainty."""
import argparse
from hashlib import sha256
import json
from math import isfinite, sqrt
from pathlib import Path

from summarize_nasa_natural import interval

MODES=("anchor","delayed","periodic")
CONTROLS=("short","recent","full_feedback","one_probe","lexical")


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def summarize(root,result,prior):
    raw=json.loads(result.read_text())
    ref=json.loads(prior.read_text())
    assert raw["baseline"]==sha(prior) and raw["source"]==ref["source"]
    assert raw["code"]==sha(root/"nasa_anchored_feedback.py")
    assert raw["protocol"]==sha(root/"NASA_ANCHORED_FEEDBACK.md")
    rows=raw["reports"]
    groups=raw["groups"]
    assert groups==ref["groups"] and len(groups)==5 and set(rows)==set(ref["reports"])
    positions=sum(row["n"] for row in rows.values())
    assert positions==6144 and len(rows)==12
    for host,row in rows.items():
        assert row["n"]==512 and all(map(isfinite,row.values()))
        for key in CONTROLS:
            assert abs(row[key]-ref["reports"][host][key])<1e-7
        for k in MODES:
            assert abs(row[f"{k}_first32"]+row[f"{k}_last96"]-row[k])<1e-8
    comparisons={}
    for mode in MODES:
        for baseline in ("recent","one_probe","delayed","full_feedback","lexical"):
            if mode!=baseline:
                comparisons[f"{mode} vs {baseline}"]=interval(rows,baseline,mode,groups)
    diagnostics={}
    for mode in MODES:
        total=lambda suffix:sum(row[f"{mode}_{suffix}"] for row in rows.values())
        avg=total("contrast")/positions
        diagnostics[mode]=dict(coverage=total("coverage")/48,anchor_share=total("anchor")/positions,
            switched=total("switch")/(48*127),contrast_mean=avg,
            contrast_sd=sqrt(max(0.,total("contrast_sq")/positions-avg**2)))
    nll={key:sum(row[key] for row in rows.values())/positions for key in (*MODES,*CONTROLS)}
    return dict(source=raw["source"],baseline=raw["baseline"],code=raw["code"],protocol=raw["protocol"],
                receipt=sha(result),nll=nll,comparisons=comparisons,diagnostics=diagnostics,
                targets=positions,reports=len(rows),groups=len(groups))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","result","prior","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root,a.result,a.prior),indent=2,sort_keys=True)+"\n")

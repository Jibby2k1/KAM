#!/usr/bin/env python3
"""Find additive-prior intervals where two guarded cache paths agree on a wrong choice."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from audit_kam_natural_data import digest
from benchmark_kam_quality_four_branch import DEVICES, aligned, top
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


PROTOCOL = "kam-four-choice-prior-agreement-interval-v1"
MAX_ABS_PRIOR = 1.0


def interval_audit(reference,shared,copied,label,radius):
    # Each reader compares the shifted label with the unchanged best competitor.
    # A second threshold enforces that the shared path would ask for a check.
    arrays=np.stack((reference,shared,copied))
    others=[j for j in range(4) if j!=label]
    other_best=arrays[:,others].max(axis=1)
    shared_competitors=np.sort(arrays[1,others])
    boundaries=(other_best-arrays[:,label]).tolist()
    boundaries += [x-arrays[1,label] for x in
                   (shared_competitors[-1]+radius,shared_competitors[-1]-radius,
                    shared_competitors[-2])]
    points=sorted({-MAX_ABS_PRIOR,MAX_ABS_PRIOR,
                   *(x for x in boundaries if -MAX_ABS_PRIOR<x<MAX_ABS_PRIOR)})
    missed=[]
    outside=[]
    for lower,upper in pairwise(points):
        shifted=arrays.copy()
        shifted[:,label]+=(lower+upper)/2
        base,main,check=map(top,shifted)
        ranked=np.sort(shifted[1])
        still_close=ranked[-1]-ranked[-2]<=radius
        if main==check and main!=base:
            wrong={"bounds":[lower,upper],"full":base,"shared_and_copied":main}
            (missed if still_close else outside).append(wrong)
    return missed,outside


def audit(work,output):
    spec_path=work/"cache-check-manifest.json"
    spec=read(spec_path)
    orig=read(work/"cache-check-summary.json")
    public={spec_path.stem:digest(spec_path)}
    answer={}
    for gpu in DEVICES:
        records=[]
        for i in range(2):
            f=work/f"cache-check-{gpu}-{i}.json"
            assert digest(f)==orig["raw_sha256"][f.stem]
            public[f.stem]=digest(f)
            data=read(f)
            for r in data["rows"]:
                for repeat,(flash,guard) in enumerate(zip(r["arms"]["flash"],r["arms"]["agreement-guard"],strict=True)):
                    if guard["copied_check"] is None:
                        continue
                    base,shared,copied=map(aligned,(flash["result"],guard["shared"],guard["copied_check"]))
                    assert top(aligned(guard["result"]))==top(base)
                    for label in range(4):
                        miss,outside=interval_audit(base,shared,copied,label,2*spec["guard_radius"][gpu])
                        records.append({"article":r["id"],"repeat":repeat,"option":label,"miss_in_check_range":miss,
                                        "miss_outside_check_range":outside})
        checked={r["article"] for r in records}
        targets=[r for r in records if r["miss_in_check_range"]]
        lengths=[sum(h-l for l,h in (z["bounds"] for z in r["miss_in_check_range"])) for r in targets]
        answer[gpu]={"naturally_checked_articles":len(checked),"naturally_checked_repeats":len(records)//4,
            "unique_articles_with_counterexample":len({r["article"] for r in targets}),
            "article_repeat_option_counterexamples":len(targets),
            "max_total_counterexample_interval":max(lengths,default=0.),"records":records}
    write_json(output,{"protocol":PROTOCOL,"max_abs_added_pooled_score":MAX_ABS_PRIOR,
        "raw_sha256":public,"source_sha256":digest(Path(__file__)),"devices":answer})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("output",type=Path)
    a=cli.parse_args()
    audit(a.work,a.output)

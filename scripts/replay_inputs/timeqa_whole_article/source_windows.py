"""Construct candidate windows from pinned original TimeQA records."""
import itertools
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"timeqa_mention_binding"))
from source import FILES, digest, key, observations, spans_in


YEARS = re.compile(r"(?<!\d)(?:1\d{3}|20\d{2})(?!\d)")
RADIUS = 70


def witness_years(context, anchor):
    lo=max(0,anchor[0]-RADIUS)
    hi=min(len(context),anchor[1]+RADIUS)
    return frozenset(int(m[0]) for m in YEARS.finditer(context,lo,hi))


def disjoint_windows(a,b):
    ap,alo,ahi,_=a
    bp,blo,bhi,_=b
    return ap!=bp or ahi+RADIUS<=blo-RADIUS or bhi+RADIUS<=alo-RADIUS


def possibilities(sample,old,new):
    values=[old[-1][0]["answer"],new[-1][0]["answer"]]
    if key(values[0])==key(values[1]) or spans_in(values[0],values[1]) or spans_in(values[1],values[0]):
        return None
    contexts=[[],[]]
    literal_counts=[]
    for spans,answer,cues in zip((old[-1],new[-1]),values,contexts):
        found={(r["para"],r["from"],r["end"]) for r in spans}
        for idx,para in enumerate(sample["paras"][1:],start=1):
            found.update((idx,a,b) for a,b in spans_in(para,answer))
        for idx,a,b in sorted(found):
            years=witness_years(sample["paras"][idx],(a,b))
            if years:
                cues.append((idx,a,b,years))
        literal_counts.append(len(found))
    anti_align=any(disjoint_windows(a,b) and a[3].isdisjoint(b[3])
                   for cs in contexts for a,b in itertools.combinations(cs,2))
    risk_each=all(any(disjoint_windows(a,b) and a[3].isdisjoint(b[3])
                   for a,b in itertools.combinations(cs,2)) for cs in contexts)
    both_true_dated=all(
        any(any(event[0]//12<=yr<=event[1]//12 for yr in witness_years(sample["paras"][r["para"]],(r["from"],r["end"])))
            for r in event[-1]) for event in (old,new)
    )
    return literal_counts, anti_align, risk_each, both_true_dated


def pair_row(sample, events, enriched):
    values = [e[-1][0]["answer"] for e in events]
    exact = [{(s["para"], s["from"], s["end"]) for s in e[-1]} for e in events]
    windows=[]
    for c,(v,expected) in enumerate(zip(values,exact)):
        spans=set(expected)
        for idx,para in enumerate(sample["paras"][1:],1):
            spans.update((idx,a,b) for a,b in spans_in(para,v))
        for i,a,b in sorted(spans):
            para=sample["paras"][i]
            lo,hi=max(0,a-220),min(len(para),b+220)
            years=sorted(witness_years(para,(a,b)))
            # The normalized position includes paragraph and within-paragraph order.
            pos=(i+a/max(1,len(para)))/len(sample["paras"])
            windows.append([c,para[lo:hi],a-lo,b-lo,max(0,a-70)-lo,
                            min(len(para),b+70)-lo,pos,[i,a,b],years,(i,a,b) in expected])
    return {"id": sample["index"], "article": sample["link"], "type": sample["type"],
            "bounds":[e[3] for e in events],"values":values,
            "windows":windows,"enriched":enriched}

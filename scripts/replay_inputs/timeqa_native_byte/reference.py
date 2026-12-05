"""Brute-force audit of the prefix cache on native selected article targets."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from tape import retrieve

REFERENCE_YEAR = re.compile(rb"(?<![0-9])(?:1[4-9][0-9]{2}|20[0-2][0-9])(?=[^0-9])")


def reference_year(prefix):
    start=prefix.rfind(b"\n")+1
    matches=list(REFERENCE_YEAR.finditer(prefix,start))
    if not matches:
        return 0
    last=matches[-1]
    return int(last[0]) if len(prefix)-(last.end()+1)<144 else 0


def reference(prefix):
    j=len(prefix)
    candidates=[]
    for i in range(max(2,j-4096),j-5):
        span=0
        for length in (2,3,4,5,6):
            if i>=length and prefix[i-length:i]==prefix[j-length:j]:
                span=length
        if span:
            candidates.append((span,i))
    return sorted(candidates,reverse=True)[:12]


def audit(docs):
    comparisons=0; date_sensitive=0
    for role in ("dev","test"):
        for text in docs[role].values():
            raw=text.encode()
            seed=int.from_bytes(hashlib.sha256(raw).digest()[:8],"little")
            rng=np.random.default_rng(seed)
            query=np.sort(rng.choice(np.arange(2,len(raw)),size=2,replace=False))
            actual=retrieve(raw,query)
            for row,j in enumerate(query):
                prefix=raw[:j]
                expected=reference(prefix)
                year=reference_year(prefix)
                assert actual["query_year"][row]==year
                assert int(actual["present"][row].sum())==len(expected)
                for pos,(span,idx) in enumerate(expected):
                    assert actual["length"][row,pos]==span
                    assert actual["lag"][row,pos]==j-idx
                    assert actual["values"][row,pos]==prefix[idx]
                    prev=reference_year(prefix[:idx])
                    assert actual["known"][row,pos]==bool(year and prev)
                    assert actual["match"][row,pos]==bool(year and prev==year)
                synthetic=prefix+b"9999 Ada Bob 2020. Replacement future"
                probe=retrieve(synthetic,np.array([j]))
                assert all(np.array_equal(values[row],probe[name][0]) for name,values in actual.items())
                comparisons+=1
                date_sensitive+=year!=0
    return {"audited_native_targets":comparisons,"targets_with_visible_year":date_sensitive,
            "exhaustive_prefix_search_agrees":True,"future_edits_leak_no_features":True}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("receipt",type=Path)
    a=p.parse_args()
    a.receipt.write_text(json.dumps(audit(json.loads(a.source.read_text())),indent=2,sort_keys=True)+"\n")

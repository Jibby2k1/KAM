"""Independently check held 129-token windows in the historical digest dtype."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from materialize import digest
from prepare_capacity import exclusions
from prepare_width import book, fed, sample, sha


def run(base, prior, work):
    port=prior.parent
    regime=port.parent
    context=regime.parent
    tok=Tokenizer.from_file(str(base/"subword-occurrence-write/model/tokenizer.json"))
    old, prior_receipts=exclusions(base,context,regime,tok)
    held=json.loads((work/"held-roster.json").read_text())
    source=json.loads((work/"sources.json").read_text())
    assert prior_receipts==source["prior_receipts"]
    overlap={}
    mask={}
    for name,row in held.items():
        path=work/"raw"/row["file"]
        assert sha(path)==source["domains"][name]["source"]
        text=book(path) if row["genre"]=="books" else fed(path)
        ids=np.asarray(tok.encode(text,add_special_tokens=False).ids,dtype=np.int32)
        assert len(ids)==source["domains"][name]["tokens"]
        windows=len(ids)-128
        locations=[i for i in range(windows) if digest(ids[i:i+129]) in old]
        targets=sample(name,ids,row["genre"])
        prefixes=np.load(work/f"tape-{name}.npz",allow_pickle=False)["x"]
        np.testing.assert_array_equal(ids[targets[:,None]+np.arange(-128,0)],prefixes)
        # A 2048-age record may use four older key items and the previous read.
        blocked=np.zeros(len(targets),dtype=bool)
        for start in locations:
            blocked |= (targets>=start) & (targets<=start+128+2054)
        intervals=[]
        for i in locations:
            if intervals and i==intervals[-1][-1]+1:
                intervals[-1][-1]=i
            else:
                intervals.append([i,i])
        overlap[name]=dict(historical_overlap=len(locations),windows=windows,
                           token_start_runs=intervals, excluded_scored_rows=int(blocked.sum()))
        mask[name]=np.flatnonzero(blocked).tolist()
    (work/"HELD_ELIGIBILITY.json").write_text(json.dumps(mask,indent=2,sort_keys=True)+"\n")
    result=dict(historical_129gram_count=len(old), comparisons=overlap, dtype="int32",
                sources=sha(work/"sources.json"), previous=prior_receipts)
    (work/"historical-overlap.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:v for k,v in overlap.items() if v["historical_overlap"]},sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("prior",type=Path)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    run(a.base,a.prior,a.work)

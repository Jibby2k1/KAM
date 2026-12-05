"""Attributed error changes at fixed held weights, using privileged edge repair."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from features import features, normalized
from models import scores
from panel import file_sha, prepare, train_input, vectorizer
from study import grouping, interval, pins, retrieval, write


def analyze(rows,docs,cases,config,expected):
    keys=sorted({tuple(sorted((i,j))) for c in cases for i,j in combinations(c["indices"],2)})
    idx={k:i for i,k in enumerate(keys)}
    link=config["selected"]["learned"]
    y=scores(features(docs,keys),config["trained"])[link]
    cut=config["cuts"][link]
    weights=config["selected"]["temperature"]
    by_world={}
    periods=np.asarray([c["period"] for c in cases])
    for design,positions in [("clean",(0,1)),("repeated",(0,1,2)),("distinct",(0,1,3))]:
        ratings=defaultdict(list)
        false_count=misses=0
        for c in cases:
            ids=[c["indices"][i] for i in positions]
            s=np.asarray([c["scores"][i] for i in positions])
            native=np.array([rows[i]["source"] for i in ids])
            actual=native[:,None]==native[None,:]
            direct=np.eye(len(ids),dtype=float)
            for i,j in combinations(range(len(ids)),2):
                direct[i,j]=direct[j,i]=y[idx[tuple(sorted((ids[i],ids[j])))]]
            accepted=direct>=cut
            false_count+=bool((accepted & ~actual).any())
            misses+=bool((actual & ~accepted).any())
            suppressed=np.where(actual,direct,-np.inf)
            restored=np.where(actual & ~accepted,cut,direct)
            corrected=np.where(actual,restored,-np.inf)
            for name,edges in (("observed",direct),("remove_false",suppressed),
                               ("restore_missing",restored),("both",corrected)):
                merged=grouping(edges,cut,"complete")
                loss,_=retrieval(s,merged,weights)
                ratings[name].append(loss)
        data={k:np.asarray(v) for k,v in ratings.items()}
        np.testing.assert_allclose(data["observed"].mean(),expected[design]["learned"]["loss"],rtol=0,atol=1e-14)
        np.testing.assert_allclose(data["both"].mean(),expected[design]["oracle"]["loss"],rtol=0,atol=1e-14)
        false=data["observed"]-data["remove_false"]
        missing=data["observed"]-data["restore_missing"]
        both=data["observed"]-data["both"]
        by_world[design]=dict(false_edges_panels=int(false_count),missing_edges_panels=int(misses),
            remove_false=interval(false,periods),restore_missing=interval(missing,periods),
            both=interval(both,periods),interaction=interval(both-false-missing,periods))
    return by_world


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw","seal","held","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    config=json.loads(a.seal.read_text())
    assert all(config[k]==v for k,v in pins(a.raw).items())
    x,*_=train_input(a.raw/"train.parquet")
    dev={normalized(t) for t in pq.read_table(a.raw/"dev.parquet",columns=["article"])["article"].to_pylist()}
    rows,docs,_,cases,_=prepare(a.raw/"held.parquet",x,vectorizer(x),dev)
    held=json.loads(a.held.read_text())
    assert held["seal"]==file_sha(a.seal)
    expected=held["results"]["conditions"]
    write(a.output,dict(seal=file_sha(a.seal),held=file_sha(a.held),
                        audit=analyze(rows,docs,cases,config,expected)))

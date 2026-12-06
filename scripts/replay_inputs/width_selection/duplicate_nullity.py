"""Measure the observable token-read dimension on opened causal banks."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit_width import sha, write
from width_geometry import weights


def check_certificate(values, w):
    _, lookup = np.unique(values, return_inverse=True)
    group = (np.arange(lookup.max()+1)[:,None]==lookup[None,:]).astype(float)
    direct=group@(np.diag(w)-np.outer(w,w))
    target=group*w-(group@w)[:,None]*w
    np.testing.assert_allclose(direct,target,atol=5e-16)
    np.testing.assert_allclose(target.sum(0),0,atol=6e-16)
    np.testing.assert_allclose(target.sum(1),0,atol=6e-16)
    assert np.linalg.matrix_rank(target,tol=5e-12)==group.shape[0]-1
    if group.shape[0] < len(values):
        _,counts=np.unique(lookup,return_counts=True)
        pair=np.flatnonzero(lookup==np.flatnonzero(counts>1)[0])[:2]
        direction=np.zeros(len(values))
        direction[pair]=np.array([1.,-1.])/w[pair]
        np.testing.assert_allclose(target@direction,0,atol=3e-15)


def run(work, out):
    source=work/"sources.json"
    docs=json.loads(source.read_text())["domains"]
    totals={}
    for capacity in (12,24):
        rows=[]
        checks=0
        for name,r in docs.items():
            if r["role"]=="held":
                continue
            path=work/f"tape-{name}.npz"
            assert sha(path)==r["sha256"]
            with np.load(path) as tape:
                curr=tape["bank"][:,1,:capacity]
            w=weights(curr)
            active=curr[...,3]>0
            for j,(b, mask) in enumerate(zip(curr,active)):
                labels=b[mask,0]
                if not len(labels):
                    continue
                amount=len(labels)
                classes=len(np.unique(labels))
                rows.append((amount,classes))
                if j % 48==0 and classes>1:
                    check_certificate(labels,w[j,mask])
                    checks+=1
        v=np.asarray(rows)
        stored=v[:,0]-1
        quiet=v[:,0]-v[:,1]
        totals[str(capacity)] = dict(targets=len(v), mean_count=float(v[:,0].mean()),
                                     mean_visible_rank=float((v[:,1]-1).mean()),
                                     mean_duplicate_nullity=float(quiet.mean()),
                                     duplicate_any=float((quiet>0).mean()),
                                     fraction_shift_excluded=int(quiet.sum())/int(stored.sum()),
                                     numerical_checks=checks)
    write(out,dict(scope="opened train and dev bank only", totals=totals, seal=sha(source)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.work,a.out)

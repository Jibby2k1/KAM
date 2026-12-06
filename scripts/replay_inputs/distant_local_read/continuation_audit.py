"""Check whether supported targets extend to multi-token copies after source lock."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from prepare_distant import book,detail, read,sha,write


def observations(tape,ids,where,length,bank,older_than=0):
    assert 1<=length<=4
    positions=where[:,None]-bank[...,1]
    supported=(bank[...,2]>0)&(bank[...,1]>older_than)
    legal=where+length<=len(ids)
    assert (positions[supported]+length<=np.broadcast_to(where[:,None],positions.shape)[supported]).all()
    support=(np.where(supported,ids[positions.clip(0,len(ids)-1)],-1)==tape["y"][:,None])
    for step in range(1,length):
        earlier=ids[(positions+step).clip(0,len(ids)-1)]
        wanted=ids[(where+step).clip(0,len(ids)-1)]
        support &= earlier==wanted[:,None]
    return support.any(1)&legal,legal


def run(work,tokenizer,out):
    plan=read(work/"sources.json")
    assert sha(tokenizer)==plan["tokenizer"]
    tok=Tokenizer.from_file(str(tokenizer))
    roster=read(work/"held-roster.json")
    results={}
    for name,meta in plan["domains"].items():
        row=roster[name]
        path=work/"raw"/row["raw"]
        assert sha(path)==meta["raw_sha256"]
        txt=detail(path,row)[0] if row["kind"]=="hansard" else book(path)
        ids=np.asarray(tok.encode(txt,add_special_tokens=False).ids,np.int32)
        seed=int.from_bytes(hashlib.sha256(("distant-dec05/"+name).encode()).digest()[:8],"big")
        start=1024 if row["kind"]=="book" else 512
        where=np.sort(np.random.default_rng(seed).choice(np.arange(start,len(ids)),meta["targets"],replace=False))
        p=work/f"tape-{name}.npz"
        assert sha(p)==meta["sha256"]
        with np.load(p,allow_pickle=False) as archive:
            tape={k:archive[k] for k in archive.files}
        np.testing.assert_array_equal(ids[where],tape["y"])
        novel_one=None
        novel_old_one=None
        doc={}
        for length in (1,2,4):
            local,valid=observations(tape,ids,where,length,tape["local"])
            full,_=observations(tape,ids,where,length,tape["full"])
            full_far,_=observations(tape,ids,where,length,tape["full"],older_than=128)
            old,_=observations(tape,ids,where,length,tape["outside512"],older_than=512)
            if length==1:
                novel_one=full_far&~local
                novel_old_one=old&~local
            doc[str(length)]=dict(within_novel_one=int((full_far&novel_one).sum()),
                                  within_novel_old_one=int((old&novel_old_one).sum()),eligible=int(valid.sum()),local=int(local.sum()),full=int(full.sum()),
                                  new_far=int((full_far&~local).sum()),old=int(old.sum()),
                                  new_old=int((old&~local).sum()))
        results[name]=doc
    groups={}
    for family in ("books","debates","all"):
        docs=[val for key,val in results.items() if family=="all" or plan["domains"][key]["family"]==family]
        groups[family]={k:{label:sum(d[k][label] for d in docs) for label in docs[0][k]} for k in docs[0]}
    write(out,dict(sources=sha(work/"sources.json"),scope="secondary label-aware continuation audit",groups=groups,docs=results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("work","tokenizer","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.work,a.tokenizer,a.out)

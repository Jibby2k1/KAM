"""Prepare nested causal context horizons with the same scored targets."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess

import numpy as np
from tokenizers import Tokenizer

from prepare import KEY, TARGETS, WINDOW, sha_file, token_keys
from readout import read,write
from temporal_tape import body


LONG=8192
COUNT=16


def past_role_files(prior,previous,learned,root):
    grouped=((prior,"tape"),(prior,"transfer_tape"),(previous,"fresh_tape"),(previous,"temporal/fresh_tape"),
             (learned,"fresh_tape"),(learned,"temporal/fresh_tape"),(root,"fresh_tape"),(root,"temporal/fresh_tape"))
    history=[]
    for source,k in grouped:
        folder=source/k
        stamp=read(folder/"receipt.json")
        for role,detail in sorted(stamp["roles"].items()):
            path=folder/f"{role}.npz"
            assert detail["sha256"]==sha_file(path)
            history.append(path)
    return history


def run(prior,previous,learned,root):
    model=read(prior/"checkpoint"/"config.json")
    assert model["max_position_embeddings"]>=LONG
    tok=Tokenizer.from_file(str(prior/"tokenizer.json"))
    raw=root/"temporal"/"raw"
    days=(root/"temporal"/"ISSUES.txt").read_text().splitlines()
    history=past_role_files(prior,previous,learned,root)
    prior_lock=read(root/"temporal"/"fresh_tape"/"receipt.json")
    dat={}
    for j,day in enumerate(days):
        path=raw/f"{day}.xml"
        assert sha_file(path)==prior_lock["source"][day]["sha256"]
        text,_=body(path,day)
        ids=np.asarray(tok.encode(text,add_special_tokens=False).ids,dtype="<u2")
        starts=np.arange(0,len(ids)-LONG+1,TARGETS)
        choices=np.random.default_rng(628819+j).permutation(starts)[:384]
        dat[day]=[ids[k:k+LONG] for k in choices]
    keys={k for role in dat.values() for row in role for k in token_keys(row[-WINDOW:])}
    with TemporaryDirectory() as work:
        a,b,c=[Path(work)/v for v in ("query","earlier","blocked")]
        a.write_bytes(b"".join(sorted(keys)))
        with b.open("wb") as stream:
            for path in history:
                with np.load(path,allow_pickle=False) as z:
                    stream.write(z["tokens"].astype("<u2",copy=False).tobytes())
        offsets,n,overlap=map(int,subprocess.run([prior/"exact_audit",a,b,c],
                check=True,text=True,capture_output=True).stdout.split())
        assert n==len(keys)
        raw_bytes=c.read_bytes()
        assert len(raw_bytes)==overlap*2*KEY
        forbidden={raw_bytes[i:i+2*KEY] for i in range(0,len(raw_bytes),2*KEY)}
    windows=[]
    names=[]
    rejections={}
    for day,rows in dat.items():
        count=reject=0
        for row in rows:
            ks=token_keys(row[-WINDOW:])
            if not forbidden.isdisjoint(ks):
                reject+=1
                continue
            windows.append(row)
            names.append(day)
            forbidden.update(ks)
            count+=1
            if count==COUNT:
                break
        assert count==COUNT,(day,count,reject)
        rejections[day]=reject
    dest=root/"length"/"nested.npz"
    np.savez(dest,tokens=np.stack(windows),groups=names)
    write(dest.with_suffix(".json"),dict(targets=len(windows)*TARGETS,groups=len(days),
        max_length=LONG,nested=sha_file(dest),prior_offsets=offsets,prior_overlap=overlap,
        candidate_prefixes=n,rejections=rejections,history={str(p):sha_file(p) for p in history}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("prior","previous","learned","root"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.prior,a.previous,a.learned,a.root)

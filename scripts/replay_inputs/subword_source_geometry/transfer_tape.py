"""Create audited external token tapes with the identical tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from tokenizers import Tokenizer

from prepare import KEY, TARGETS, WINDOW, sha_file, token_keys


def read(path):
    return json.loads(path.read_text())


def gather(source, tokenizer):
    raw=read(source/"clean-receipt.json")
    rows={}
    tok=Tokenizer.from_file(str(tokenizer))
    for i,(k,meta) in enumerate(sorted(raw["documents"].items())):
        path=source/"clean"/f"{k}.txt"
        assert sha_file(path)==meta["body_sha256"]
        t=tok.encode(path.read_text(),add_special_tokens=False).ids
        ids=np.asarray(t,dtype="<u2")
        available=np.arange(0,len(ids)-WINDOW+1,TARGETS)
        assert len(available)>=96,(k,len(available))
        indices=np.random.default_rng(954517+i).permutation(available)[:min(180,len(available))]
        rows[k]=[ids[j:j+WINDOW] for j in indices]
    return rows,raw


def filter_all(rows,native,exe):
    keys={w for candidates in rows.values() for item in candidates for w in token_keys(item)}
    original=read(native/"receipt.json")
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        a,b,c=(p/k for k in ("queries","train","matched"))
        a.write_bytes(b"".join(sorted(keys)))
        with b.open("wb") as f:
            for role,info in sorted(original["roles"].items()):
                path=native/f"{role}.npz"
                assert sha_file(path)==info["sha256"]
                with np.load(path,allow_pickle=False) as z:
                    f.write(z["tokens"].astype("<u2",copy=False).tobytes())
        output=subprocess.run([exe,a,b,c],check=True,text=True,capture_output=True)
        total,n,overlap=map(int,output.stdout.split())
        assert n==len(keys)
        assert total==sum(x["windows"] for x in original["roles"].values())*(WINDOW-KEY+1)
        data=c.read_bytes()
        assert len(data)==overlap*2*KEY
        blocked={data[i:i+2*KEY] for i in range(0,len(data),2*KEY)}
    result={"book":[],"fr":[]}
    reject={}
    for k,items in rows.items():
        keep=[]
        rejection=0
        for item in items:
            q=token_keys(item)
            if not blocked.isdisjoint(q):
                rejection+=1
                continue
            blocked.update(q)
            keep.append(item)
            if len(keep)==96:
                break
        assert len(keep)>=80,(k,len(keep))
        result[k.split("-")[0]].extend((k,item) for item in keep)
        reject[k]=dict(accepted=len(keep),excluded=rejection)
    return result,dict(earlier_offsets=total,candidate_prefixes=n,exact_overlaps=overlap,counts=reject)


def build(source,root,out,exe):
    tokenizer=root/"tokenizer.json"
    items,records=gather(source,tokenizer)
    chosen,audit=filter_all(items,root/"tape",exe)
    out.mkdir(mode=0o700,exist_ok=False)
    roles={}
    for k,rows in chosen.items():
        docs,raw=zip(*rows,strict=True)
        keys=sorted(set(docs))
        assert len(keys)==8
        path=out/f"{k}.npz"
        np.savez(path,tokens=np.stack(raw),hosts=np.asarray(docs))
        roles[k]=dict(sha256=sha_file(path),windows=len(rows),targets=len(rows)*TARGETS,documents=len(keys))
    d=dict(roles=roles,audit=audit,tokenizer=sha_file(tokenizer),
           original=sha_file(root/"tape"/"receipt.json"),sources=sha_file(source/"clean-receipt.json"))
    (out/"receipt.json").write_text(json.dumps(d,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","root","out","scanner"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    build(a.source,a.root,a.out,a.scanner.resolve())

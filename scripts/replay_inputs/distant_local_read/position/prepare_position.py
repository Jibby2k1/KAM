"""Register stem-preserving absolute-position and prefix-content controls."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from prepare_distant import book,detail,read,sha,write


def run(parent,tok_file,out):
    source=read(parent/"sources.json")
    assert sha(tok_file)==source["tokenizer"]
    tok=Tokenizer.from_file(str(tok_file))
    roster=read(parent/"held-roster.json")
    docs={}
    for key,spec in source["domains"].items():
        row=roster[key]
        raw=parent/"raw"/row["raw"]
        assert sha(raw)==spec["raw_sha256"]
        text=book(raw) if row["kind"]=="book" else detail(raw,row)[0]
        ids=np.asarray(tok.encode(text,add_special_tokens=False).ids,np.uint16)
        seed=int.from_bytes(hashlib.sha256(("distant-dec05/"+key).encode()).digest()[:8],"big")
        cap=1024 if row["kind"]=="book" else 512
        all_t=np.sort(np.random.default_rng(seed).choice(np.arange(cap,len(ids)),spec["targets"],replace=False))
        eligible=np.flatnonzero(all_t>=2048)
        take=np.sort(np.random.default_rng(710591).choice(eligible,64,replace=False))
        t=all_t[take]
        x=ids[t[:,None]+np.arange(-512,0)]
        donor=ids[t[:,None]+np.arange(-2048,-1664)]
        assert np.all(t-1665<t)
        tape=parent/f"tape-{key}.npz"
        assert sha(tape)==spec["sha256"]
        with np.load(tape,allow_pickle=False) as f:
            np.testing.assert_array_equal(f["x"][take],x)
            np.testing.assert_array_equal(f["y"][take],ids[t])
        dest=out/f"position-{key}.npz"
        np.savez_compressed(dest,x=x,y=ids[t],donor=donor,rows=take)
        docs[key]=dict(tape=sha(dest),parent=spec["sha256"],family=spec["family"],
                       targets=len(t),eligible=len(eligible))
    write(out/"sources.json",dict(domains=docs,parent=sha(parent/"sources.json"),tokenizer=sha(tok_file)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","tokenizer","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.parent,a.tokenizer,a.out)

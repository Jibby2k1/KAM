"""Enumerate native and causal value-shift panels using a pinned count model."""
import argparse
from pathlib import Path

from native_count import raw,train
from native_tape import sha,write
from signed import read
from strong_features import save,wire


def build(parent,external,out):
    count=parent/"run"/"count-fit.json"
    selected=read(count)
    original=parent/"tape"
    assert selected["tape"]==sha(original/"receipt.json")
    fresh=external/"receipt.json"
    assert read(fresh)["original"]==selected["tape"]
    model=train(raw(original,"train")[0])
    out.mkdir(mode=0o700,exist_ok=True)
    roles={}
    for domain in ("wiki","crec"):
        r,b,d=wire(external,domain)
        for condition in ("clean","shift"):
            name=f"{domain}-{condition}"
            roles[name]=save(out,name,r,b,d,model,selected,True,shift=condition=="shift")
    write(out/"held-features.json",dict(count=sha(count),fresh=sha(fresh),roles=roles))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","external","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    build(a.parent,a.external,a.out)

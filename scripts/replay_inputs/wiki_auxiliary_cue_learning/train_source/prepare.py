"""Prepare two matched auxiliary training views using only the sealed train bytes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from cue_source import WORD, apply_case, band, casing, hamming, replace, vocabulary


def views(raw, banks):
    marks=[(m.start(),m.end(),m[0]) for m in WORD.finditer(raw) if m.start()>0 and m.end()<len(raw)]
    for i,(start,end,word) in enumerate(marks):
        width=len(word)
        if not 5<=width<=12 or start<32:
            continue
        past=marks[:i]
        match=[(a,b,w) for a,b,w in past if w.lower()==word.lower()]
        if len(match)!=1:
            continue
        a,b,earlier=match[0]
        d0=start-a
        shape=casing(earlier)
        if not shape or d0>112 or b>start-17:
            continue
        negative=[(abs(a-c),c,d,sham) for c,d,sham in past
                  if b<=start-17 and d<=start-17 and abs(a-c)<=24 and band(start-c)==band(d0)
                  and len(sham)==width and casing(sham)==shape and sham.lower()!=earlier.lower()]
        used={w.lower() for _,_,w in marks}
        options=[apply_case(w,shape) for w in banks[width] if w not in used]
        if not negative or not options:
            continue
        options.sort(key=lambda n:sha256(raw+b"\0"+n).digest())
        for _,c,d,sham in sorted(negative):
            new=next((n for n in options if hamming(earlier,n)==hamming(sham,n)), None)
            if new is None:
                continue
            preserved=replace(raw,(c,d),new)
            erased=replace(raw,(a,b),new)
            assert preserved != erased and len(erased)==len(raw)
            assert preserved[start-17:]==erased[start-17:]==raw[start-17:]
            assert hamming(raw,preserved)==hamming(raw,erased)
            return start,end,d0,preserved,erased
    return None


def fixture():
    from collections import defaultdict
    text=(b"x"*67+b" river -- tiger "+b"blah filler "*2+b"wide river *")
    value=views(text,defaultdict(list,{5:[b"green",b"wools",b"cloud",b"sheep"]}))
    assert value is not None
    start,end,_,kept,removed=value
    assert kept[start:end]==removed[start:end]==b"river"
    assert kept.count(b"river")==2 and removed.count(b"river")==1


def main(tape,out):
    base=(tape/"tape.safe.json").read_bytes()
    lock=json.loads(base)
    training=tape/"train-bytes.npy"
    assert sha256(training.read_bytes()).hexdigest()==lock["train"]["byte_array_sha256"]
    data=np.load(training,allow_pickle=False)
    banks=vocabulary(data)
    clean,erased,index,starts,ends=[],[],[],[],[]
    distance=Counter()
    for i,line in enumerate(data):
        item=views(line.tobytes(),banks)
        if item is None:
            continue
        l,r,d,u,v=item
        index.append(i)
        starts.append(l)
        ends.append(r)
        clean.append(u)
        erased.append(v)
        distance[band(d)]+=1
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    wire=out/"train-cues.npz"
    np.savez_compressed(wire,index=np.asarray(index,np.int32),start=np.asarray(starts,np.uint8),
                        end=np.asarray(ends,np.uint8),intact_cue=np.frombuffer(b"".join(clean),np.uint8).reshape(-1,129),
                        erased_cue=np.frombuffer(b"".join(erased),np.uint8).reshape(-1,129))
    result={"tape_sha256":sha256(base).hexdigest(),"wire_sha256":sha256(wire.read_bytes()).hexdigest(),
            "count":len(clean),"distance_counts":dict(distance),"registered_source_gate":len(clean)>=1024}
    (out/"aux.safe.json").write_text(json.dumps(result,sort_keys=True,allow_nan=False)+"\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("tape",type=Path,nargs="?")
    p.add_argument("out",type=Path,nargs="?")
    a=p.parse_args()
    fixture()
    if a.tape is not None:
        main(a.tape,a.out)

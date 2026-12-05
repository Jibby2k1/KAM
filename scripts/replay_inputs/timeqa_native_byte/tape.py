"""Build matched ordinary byte windows and prefix-only continuation records."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import re

import numpy as np

WIDTH, K, MEMORY = 128, 12, 4096
YEAR = re.compile(rb"(?<![0-9])(?:1[4-9][0-9]{2}|20[0-2][0-9])(?![0-9])")


def years(text):
    tags=np.zeros(len(text),dtype=np.int16)
    for m in YEAR.finditer(text):
        # The right boundary is consumed before attaching the year.
        at=m.end()+1
        if at>=len(text) or text[m.end():at]==b"\n":
            continue
        stop=min(at+144,len(text))
        end=text.find(b"\n",at,stop)
        if end>=0:
            stop=end+1
        tags[at:stop]=int(m[0])
    return tags


def retrieve(text, targets):
    date=years(text)
    n=len(targets)
    data={
        "present":np.zeros((n,K),bool),"values":np.zeros((n,K),np.uint8),
        "length":np.zeros((n,K),np.uint8),"lag":np.zeros((n,K),np.uint16),
        "match":np.zeros((n,K),bool),"known":np.zeros((n,K),bool),
        "query_year":date[targets],"active":np.zeros(n,bool),"conflict":np.zeros(n,bool),
    }
    cursor=0
    past={}
    for j in range(2,len(text)):
        keys=[text[j-l:j] for l in (6,5,4,3,2) if j>=l]
        if cursor<n and targets[cursor]==j:
            included={}
            for token in keys:
                for p in reversed(past.get(token,())):
                    if p<j-MEMORY:
                        break
                    if p<=j-6 and p not in included:
                        included[p]=len(token)
                    if len(included)==K:
                        break
                if len(included)==K:
                    break
            found=list(included)
            m=len(found)
            if m:
                record_year=date[found]
                match=(date[j]!=0)&(record_year==date[j])
                known=(date[j]!=0)&(record_year!=0)
                values=np.fromiter((text[idx] for idx in found),dtype=np.uint8)
                data["present"][cursor,:m]=True
                data["values"][cursor,:m]=values
                data["length"][cursor,:m]=list(included.values())
                data["lag"][cursor,:m]=j-np.array(found)
                data["match"][cursor,:m]=match
                data["known"][cursor,:m]=known
                data["active"][cursor]=np.any(match)&np.any(known&~match)
                data["conflict"][cursor]=data["active"][cursor]&np.any(
                    values[match,None]!=values[None,known&~match]
                )
            cursor+=1
        if cursor==n:
            break
        # Older continuation values become visible after their own prediction.
        for token in keys:
            queue=past.get(token)
            if queue is None:
                queue=past[token]=deque(maxlen=40)
            queue.append(j)
    if cursor!=n:
        raise ValueError("target cursor did not exhaust the scored offsets")
    return data


def tape(documents,role):
    grouped=[]; hashes=set(); arts=[]
    accum={}
    for title,text in documents.items():
        raw=text.encode()
        start=np.arange(0,len(raw)-WIDTH,WIDTH)
        if role!="train" and len(start)>24:
            seed=int.from_bytes(hashlib.sha256(title.encode()).digest()[:8],"little")
            start=np.sort(np.random.default_rng(seed).choice(start,24,replace=False))
        if not len(start):
            continue
        windows=np.stack([np.frombuffer(raw[i:i+WIDTH+1],dtype=np.uint8) for i in start])
        hashes.update(hashlib.sha256(w.tobytes()).hexdigest() for w in windows)
        grouped.append(windows)
        arts.extend([title]*len(windows))
        if role=="train":
            continue
        offsets=(start[:,None]+np.arange(1,WIDTH+1)).ravel()
        # First offset has no legal 2-byte suffix, but is still scored.
        eligible=offsets>=2
        meta=retrieve(raw,offsets[eligible])
        for name,values in meta.items():
            out=np.zeros((len(offsets),)+values.shape[1:],dtype=values.dtype)
            out[eligible]=values
            accum.setdefault(name,[]).append(out)
    card=np.concatenate(grouped)
    data={"windows":card}
    if role!="train":
        data["article"]=np.array(arts)
        data.update({k:np.concatenate(values) for k,values in accum.items()})
    return data,hashes


def fixture():
    prefix=b"In 1991 the actor met Bob. In 1992 the actor met Dan. In 1991 the actor met "
    j=len(prefix)
    first=retrieve(prefix+b"B?",np.array([j]))
    second=retrieve(prefix+b"123455new year",np.array([j]))
    for k in first:
        np.testing.assert_array_equal(first[k],second[k])
    assert first["active"][0] and first["conflict"][0]
    digit=b"Claim in 1990 Paris went well. Claim in 199"
    k=len(digit)
    left=retrieve(digit+b"1 Paris.",np.array([k]))
    right=retrieve(digit+b"X Paris.",np.array([k]))
    for feature in left:
        np.testing.assert_array_equal(left[feature],right[feature])
    assert left["query_year"][0]==1990
    doc=b"In 2001,\nNo date here. In 2005, yes"
    label=years(doc)
    assert label[doc.index(b"No")]==0 and label[-1]==2005


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("documents",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    fixture()
    docs=json.loads(a.documents.read_text())
    seen=set();result={}
    for role in ("test","dev","train"):
        data,hashes=tape(docs[role],role)
        if seen&hashes:
            raise ValueError(f"exact window overlap across splits for {role}")
        seen.update(hashes)
        path=a.out/f"{role}-tape.npz"
        np.savez_compressed(path,**data)
        with path.open("rb") as f:
            sha=hashlib.file_digest(f,"sha256").hexdigest()
        result[role]={"windows":len(data["windows"]),"targets":len(data["windows"])*WIDTH,
                      "distinct_windows":len(hashes),"sha256":sha}
        if role!="train":
            result[role].update({"date_active":int(data["active"].sum()),
                                 "date_conflict":int(data["conflict"].sum())})
    (a.out/"tape-receipt.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")

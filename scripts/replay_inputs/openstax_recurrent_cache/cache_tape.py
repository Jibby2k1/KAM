"""Make matched 128- and 4096-byte causal suffix retrieval tapes."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

WIDTH=128
K=12
LIMITS=(128,4096)


def retrieve(text,targets):
    wanted=0
    past={}
    shape=(len(targets),K)
    info={limit:{"values":np.zeros(shape,np.uint8),"length":np.zeros(shape,np.uint8),
                 "lag":np.zeros(shape,np.uint16)} for limit in LIMITS}
    for j in range(2,len(text)):
        keys=[text[j-k:j] for k in range(min(6,j),1,-1)]
        if wanted<len(targets) and targets[wanted]==j:
            candidates={limit:{} for limit in LIMITS}
            for key in keys:
                for i in reversed(past.get(key,())):
                    age=j-i
                    if age>LIMITS[-1]:
                        break
                    if age>=6:
                        for lim in LIMITS:
                            seen=candidates[lim]
                            if age<=lim and len(seen)<K:
                                seen.setdefault(i,len(key))
                if all(len(c)==K for c in candidates.values()):
                    break
            for lim,seen in candidates.items():
                out=info[lim]
                for k,(i,length) in enumerate(seen.items()):
                    out["values"][wanted,k]=text[i]
                    out["length"][wanted,k]=length
                    out["lag"][wanted,k]=j-i
            wanted+=1
        if wanted==len(targets):
            break
        for key in keys:
            q=past.get(key)
            if q is None:
                q=past[key]=deque(maxlen=40)
            q.append(j)
    if wanted!=len(targets):
        raise ValueError("scoring offsets not exhausted")
    return info


def brute(text,j,limit):
    found=[]
    for i in range(max(2,j-limit),j-5):
        lengths=[k for k in range(2,min(6,i)+1) if text[i-k:i]==text[j-k:j]]
        if lengths:
            found.append((max(lengths),i))
    return sorted(found,reverse=True)[:K]


def prepare(documents,role):
    groups=[];chapters=[]
    arrays={limit:{} for limit in LIMITS}
    checked=0
    for name,value in documents.items():
        text=value.encode()
        starts=np.arange(0,len(text)-WIDTH,WIDTH)
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],"big"))
        if role!="train" and len(starts)>64:
            starts=np.sort(rng.choice(starts,64,replace=False))
        if not len(starts):
            continue
        rows=np.stack([np.frombuffer(text[i:i+WIDTH+1],dtype=np.uint8) for i in starts])
        groups.append(rows)
        chapters.extend([name]*len(rows))
        if role=="train":
            continue
        targets=(starts[:,None]+np.arange(1,WIDTH+1)).ravel()
        valid=targets>=2
        result=retrieve(text,targets[valid])
        probes=np.sort(rng.choice(np.flatnonzero(valid),5,replace=False))
        for lim in LIMITS:
            info=result[lim]
            carry=np.flatnonzero(valid)
            for index in probes:
                j=targets[index]
                row=np.searchsorted(carry,index)
                expected=brute(text,j,lim)
                for k,(length,end) in enumerate(expected):
                    assert info["length"][row,k]==length
                    assert info["lag"][row,k]==j-end
                    assert info["values"][row,k]==text[end]
                assert int((info["length"][row]>0).sum())==len(expected)
                altered=text[:j]+b"changed unseen suffix 765.txt"
                check=retrieve(altered,np.array([j]))[lim]
                assert all(np.array_equal(v[row],check[k][0]) for k,v in info.items())
                checked+=1
            for key,v in info.items():
                out=np.zeros((len(targets),K),dtype=v.dtype)
                out[valid]=v
                arrays[lim].setdefault(key,[]).append(out)
    windows=np.concatenate(groups)
    pack={"windows":windows}
    if role!="train":
        pack["chapter"]=np.array(chapters)
        for lim,info in arrays.items():
            pack.update({f"{lim}_{k}":np.concatenate(v) for k,v in info.items()})
    return pack,checked


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("documents",type=Path);p.add_argument("root",type=Path)
    a=p.parse_args()
    roles=json.loads(a.documents.read_text())
    receipt={}
    seen=set()
    for role,docs in roles.items():
        pack,checked=prepare(docs,role)
        hashes={hashlib.sha256(w.tobytes()).hexdigest() for w in pack["windows"]}
        if hashes&seen:
            raise ValueError(f"shared byte windows across splits at {role}")
        seen.update(hashes)
        path=a.root/f"{role}.npz"
        np.savez_compressed(path,**pack)
        with path.open("rb") as f:
            checksum=hashlib.file_digest(f,"sha256").hexdigest()
        receipt[role]={"windows":len(pack["windows"]),"targets":len(pack["windows"])*WIDTH,
                       "chapter_count":len(docs),"exact_prefix_checks":checked,"sha256":checksum}
    (a.root/"cache-tape-receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")

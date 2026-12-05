"""Recover strictly earlier query/key contexts and sketch their outer positional bigrams."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate_read import WIDTH, get, prior

DIM=64
NEAR=6
OUTER=32
K=12


def positional_sketch(bytes_, valid):
    """Order is nearest first, starting at byte seven. Padding never hashes."""
    v1=bytes_[...,:-1].astype(np.uint32)
    v2=bytes_[...,1:].astype(np.uint32)
    bucket=np.minimum(np.arange(OUTER-NEAR-1)//7,3).astype(np.uint32)
    z=(v1*256+v2+(bucket<<16))^np.uint32(0x7d14f6e3)
    z=((z>>np.uint32(16))^z)*np.uint32(0x45d9f3b)
    z=((z>>np.uint32(16))^z)*np.uint32(0x45d9f3b)
    z=(z>>np.uint32(16))^z
    columns=(z&(DIM-1)).ravel()
    sign=np.where(z&(1<<12),1,-1).astype(np.int8)
    sign*=valid[...,:-1]&valid[...,1:]
    out=np.zeros((len(bytes_),DIM),np.int8)
    np.add.at(out,(np.repeat(np.arange(len(bytes_)),len(bucket)),columns),sign.ravel())
    return out


def windows_for(text,label):
    starts=np.arange(0,len(text)-WIDTH,WIDTH)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],"big"))
    return np.sort(rng.choice(starts,64,replace=False)) if len(starts)>64 else starts


def contexts(doc,text_indices):
    offsets=np.arange(1,OUTER+1)
    relative=text_indices[:,None]-offsets
    present=relative>=0
    return doc[np.maximum(relative,0)],present


def augment(documents,data,keep=None):
    names=data["chapter"]
    if keep is None:
        keep=np.ones(len(names),bool)
    groups=[]
    cursor=0
    checked=0
    long_hits=0
    for label,doc in documents.items():
        bytes_=np.frombuffer(doc.encode(),dtype=np.uint8)
        starts=windows_for(bytes_,label)
        sl=slice(cursor,cursor+len(starts))
        cursor+=len(starts)
        np.testing.assert_array_equal(names[sl],np.repeat(label,len(starts)))
        wanted=keep[sl]
        if not wanted.any():
            continue
        offsets=starts[wanted,None]+np.arange(WIDTH+1)
        np.testing.assert_array_equal(bytes_[offsets],data["windows"][sl][wanted])
        q=offsets[:,1:]
        size=(len(q),WIDTH,K)
        present=data["4096_length"][sl.start*WIDTH:sl.stop*WIDTH].reshape(len(starts),WIDTH,K)[wanted]>0
        ages=data["4096_lag"][sl.start*WIDTH:sl.stop*WIDTH].reshape(len(starts),WIDTH,K)[wanted]
        k=q[...,None]-ages
        if (k[present]<2).any() or (ages[present]<6).any():
            raise ValueError("noncausal historical candidate")
        target=data["4096_values"][sl.start*WIDTH:sl.stop*WIDTH].reshape(len(starts),WIDTH,K)[wanted]
        np.testing.assert_array_equal(bytes_[k[present]],target[present])
        ids,index=np.unique(np.r_[q.ravel(),k[present]],return_inverse=True)
        c,valid=contexts(bytes_,ids)
        sketches=positional_sketch(c[:,NEAR:],valid[:,NEAR:])
        qid=index[:q.size].reshape(q.shape)
        kid=index[q.size:]
        qenc=sketches[qid]
        kenc=np.zeros((*size,DIM),np.int8)
        kenc[present]=sketches[kid]
        same=(c[qid][np.where(present)[:2]]==c[kid])&valid[kid]
        exact=np.cumprod(same,axis=-1).sum(axis=-1)
        suffix=data["4096_length"][sl.start*WIDTH:sl.stop*WIDTH].reshape(len(starts),WIDTH,K)[wanted]
        np.testing.assert_array_equal(np.minimum(exact,6),suffix[present])
        lex=np.zeros((*size,2),np.uint8)
        lex[present,0]=np.maximum(exact-6,0).astype(np.uint8)
        lex[present,1]=same[:,6:].sum(axis=-1).astype(np.uint8)
        # Row-level prefix invariance fixture: edits at and after the query
        # leave all earlier features and candidate values unchanged.
        j=q[0,min(WIDTH-1,75)]
        prior_keys=k[0,min(WIDTH-1,75),present[0,min(WIDTH-1,75)]]
        probes=np.r_[j,prior_keys]
        edited=bytes_.copy()
        edited[j:]^=np.uint8(41)
        c1,v1=contexts(bytes_,probes)
        c2,v2=contexts(edited,probes)
        np.testing.assert_array_equal(c1[v1],c2[v2])
        np.testing.assert_array_equal(bytes_[prior_keys],edited[prior_keys])
        checked+=int(present.sum())
        long_hits+=int((exact>6).sum())
        groups.append((qenc,kenc,lex))
    if cursor!=len(names):
        raise ValueError("failed to reconstruct all windows")
    ctx=dict(zip(("query","key","long_features"),map(np.concatenate,zip(*groups))))
    nt={k:v[keep if k in ("chapter","windows") else keep.repeat(WIDTH)] for k,v in data.items()}
    return {**nt,**ctx},{"windows":int(keep.sum()),"verified_candidate_positions":checked,"long_matches":long_hits}


def subset(data,n):
    order=np.random.default_rng(19261).permutation(len(data["windows"]))
    if len(order)<n:
        raise ValueError("insufficient original scoring windows")
    keep=np.zeros(len(order),bool)
    keep[order[:n]]=True
    return keep


def fit_data(root,old,switch):
    docs=json.loads((switch/"documents.json").read_text())
    previous=json.loads((old/"documents.json").read_text())
    specs=(("economics",switch,docs["economics"],512),
           ("philosophy",switch,docs["philosophy"],512),
           ("dev",old,previous["dev"],512))
    results={}
    for name,folder,document,n in specs:
        native=get(folder,name)
        pack,receipt=augment(document,native,subset(native,n))
        path=root/f"{name}.npz"
        np.savez_compressed(path,**pack)
        results[name]={"native_sha256":prior.stamp(folder/f"{name}.npz"),
                       "context_sha256":prior.stamp(path),**receipt}
    prior.write(root/"training-source.json",results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","old","switch"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    fit_data(a.root,a.old,a.switch)

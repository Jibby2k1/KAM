"""Produce strict causal GPT-2 subword candidate and clause-write tapes."""
import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from tokenizers import Tokenizer

VOCAB=50257
TARGETS=64
INNER=4
DIM=48
K=12
SOURCES={
    "darwin":("1228",14,r"^CHAPTER ([IVXLCDM]+)\.[ \t]*$","362142cb7c6f90850477520cfe2a62fe423ae92ea8eb6d9cd8b30ddb39de60b9"),
    "dickens":("1400",59,r"^Chapter ([IVXLCDM]+)\.[ \t]*$","9a637118af8e953e9764ec603d9b0a032883384d465acac2e27966a80cf1c6f8"),
    "doyle":("1661",12,r"^([IVXLCDM]+)\. [A-Z][^\n]+$","922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0"),
}
TOKENIZER="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


def norm(x):
    return " ".join(unicodedata.normalize("NFKC",x).casefold().split())


def book(path,domain,count,pattern,digest):
    if sha(path)!=digest:
        raise ValueError(f"raw source changed: {path.name}")
    whole=path.read_text(encoding="utf-8-sig")
    body=whole.split("*** START OF THE PROJECT GUTENBERG EBOOK",1)[1].split("*** END OF THE PROJECT GUTENBERG EBOOK",1)[0]
    titles=list(re.finditer(pattern,body,re.M))
    if len(titles)!=count or len(set(t[1] for t in titles))!=count:
        raise ValueError(f"wrong contents boundaries for {domain}")
    for i,title in enumerate(titles):
        end=titles[i+1].start() if i+1<len(titles) else len(body)
        content=body[title.end():end]
        if domain=="darwin":
            content=re.split(r"(?im)^GLOSSARY\b|^INDEX\s*$",content)[0]
        para=[" ".join(x.split()) for x in re.split(r"\n\s*\n",content) if x.strip()]
        yield f"{domain}:{i+1:02d}",para


def tokenize(tok,text):
    return np.asarray(tok.encode(text,add_special_tokens=False).ids,np.int32)


def prefix_sketch(tokens,stop,delimiters):
    end=max(0,stop-INNER)
    start=max(0,end-48)
    last=np.flatnonzero(delimiters[tokens[start:end]])
    if len(last):
        start+=int(last[-1])+1
    values=tokens[start:end].astype(np.int64)
    h=(values*71237)^(values>>4)^((values*15767)>>12)
    buckets=h%DIM
    signs=1-2*((h>>8)&1)
    out=np.zeros(DIM,np.int8)
    np.add.at(out,buckets,signs)
    return out


def retrieve(tokens,targets,delimiters):
    wanted=0
    seen={}
    n=len(targets)
    out={"value":np.zeros((n,K),np.int32),"depth":np.zeros((n,K),np.uint8),
         "age":np.zeros((n,K),np.uint16),"key":np.zeros((n,K,DIM),np.int8),
         "query":np.zeros((n,DIM),np.int8)}
    sketches={}
    def sketch(i):
        if i not in sketches:
            sketches[i]=prefix_sketch(tokens,i,delimiters)
        return sketches[i]
    for t in range(max(1,int(targets[0])-2048),int(targets[-1])+1):
        keys=[tuple(tokens[t-j:t]) for j in range(min(4,t),0,-1)]
        if targets[wanted]==t:
            found={}
            for key in keys:
                for i in reversed(seen.get(key,())):
                    if t-i>2048:
                        break
                    if t-i>=8:
                        found.setdefault(i,len(key))
                    if len(found)==K:
                        break
                if len(found)==K:
                    break
            out["query"][wanted]=sketch(t)
            for k,(i,d) in enumerate(found.items()):
                out["value"][wanted,k]=tokens[i]
                out["depth"][wanted,k]=d
                out["age"][wanted,k]=t-i
                out["key"][wanted,k]=sketch(i)
            wanted+=1
            if wanted==n:
                break
        for key in keys:
            seen.setdefault(key,deque(maxlen=24)).append(t)
    if wanted!=n:
        raise ValueError("missed requested target")
    return out


def reference(tokens,t):
    found=[]
    for i in range(max(1,t-2048),t-7):
        d=0
        while d<4 and i>d and tokens[t-d-1]==tokens[i-d-1]:
            d+=1
        if d:
            found.append((d,i))
    return sorted(found,reverse=True)[:K]


def tape(chapters,tok,delimiters,seen,max_windows):
    windows=[]
    groups=[]
    features=[]
    fixture=0
    skipped=0
    for name,doc in chapters.items():
        tokens=tokenize(tok,doc)
        starts=np.arange(0,len(tokens)-128,64)
        gen=np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],"big"))
        if len(starts)>max_windows:
            starts=np.sort(gen.choice(starts,max_windows,replace=False))
        if not len(starts):
            raise ValueError(f"no token windows in {name}")
        sequence=tokens[starts[:,None]+np.arange(129)]
        keep=[]
        for row in sequence:
            digest=hashlib.sha256(row.tobytes()).hexdigest()
            keep.append(digest not in seen)
            seen.add(digest)
        keep=np.asarray(keep)
        skipped+=int((~keep).sum())
        if not keep.any():
            raise ValueError(f"all scored windows duplicate in {name}")
        seq=sequence[keep]
        targets=(starts[keep,None]+np.arange(65,129)).ravel()
        actual=retrieve(tokens,targets,delimiters)
        for i in gen.choice(len(targets),min(4,len(targets)),replace=False):
            t=targets[i]
            brute=reference(tokens,t)
            assert len(brute)==np.count_nonzero(actual["depth"][i])
            for j,(depth,key) in enumerate(brute):
                assert actual["age"][i,j]==t-key and actual["depth"][i,j]==depth
                assert actual["value"][i,j]==tokens[key]
                np.testing.assert_array_equal(actual["key"][i,j],prefix_sketch(tokens,key,delimiters))
            mutant=tokens.copy()
            mutant[t:]=(mutant[t:]+119)%VOCAB
            independent=retrieve(mutant,np.asarray([t]),delimiters)
            assert all(np.array_equal(v[i],independent[k][0]) for k,v in actual.items())
            fixture+=1
        windows.append(seq)
        groups.extend([name]*len(seq))
        features.append(actual)
    return {"windows":np.concatenate(windows),"groups":np.asarray(groups),
            **{k:np.concatenate([v[k] for v in features]) for k in features[0]}},fixture,skipped


def build(root,old,opened,other_books):
    tokenizer=root/"model"/"tokenizer.json"
    if sha(tokenizer)!=TOKENIZER:
        raise ValueError("pinned tokenizer changed")
    tok=Tokenizer.from_file(str(tokenizer))
    if tok.get_vocab_size()!=VOCAB:
        raise ValueError("wrong vocabulary")
    delimiters=np.array([tok.id_to_token(i).strip("Ġ") in (".","?","!",";",":","Ċ") for i in range(VOCAB)])
    old_text=json.loads((old/"documents.json").read_text())
    new_text=json.loads((opened/"documents.json").read_text())
    other=json.loads((other_books/"documents.json").read_text()) if (other_books/"documents.json").is_file() else {}
    previous={norm(p) for batch in [*old_text.values(),*new_text.values(),*other.values()]
              for doc in batch.values() for p in doc.splitlines()}
    for number in ("1342","2701","23"):
        earlier=(other_books/f"{number}.txt").read_text(encoding="utf-8-sig")
        previous.update(norm(x) for x in re.split(r"\n\s*\n",earlier) if x.strip())
    docs={}
    for name,(number,count,pattern,digest) in SOURCES.items():
        docs[name]=dict(book(root/"raw"/f"{number}.txt",name,count,pattern,digest))
    repeats=Counter(norm(p) for book_ in docs.values() for paras in book_.values() for p in paras)
    specs={"fit":{**new_text["economics"],**new_text["philosophy"]},
           "dev":{**old_text["test_government"],**old_text["test_history"]}}
    meta={}
    for name,chapters in docs.items():
        trimmed={k:[p for p in v if norm(p) not in previous and repeats[norm(p)]==1] for k,v in chapters.items()}
        specs[name]={k:"\n".join(v) for k,v in trimmed.items()}
        meta[name]={"excluded_paragraphs":sum(len(v)-len(trimmed[k]) for k,v in chapters.items()),
                    "source_sha256":SOURCES[name][-1],
                    "source_url":f"https://www.gutenberg.org/ebooks/{SOURCES[name][0]}"}
    prior_train=[tokenize(tok,x) for x in old_text["train"].values()]
    ids=np.concatenate(prior_train)
    ends=np.cumsum([len(x) for x in prior_train])
    np.savez_compressed(root/"count-train.npz",ids=ids,ends=ends,delimiters=delimiters)
    seen={hashlib.sha256(t[i:i+129].tobytes()).hexdigest()
          for t in prior_train for i in range(len(t)-128)}
    sources={}
    for name,chapters in specs.items():
        packed,n,removed=tape(chapters,tok,delimiters,seen,12)
        output=root/f"{name}.npz"
        np.savez_compressed(output,**packed)
        sources[name]={**meta.get(name,{}),"sha256":sha(output),"windows":len(packed["windows"]),
                       "targets":len(packed["windows"])*TARGETS,"chapters":len(chapters),
                       "future_brute_fixtures":n,"exact_overlap_exclusions":removed}
    write(root/"source-receipt.json",{"tokenizer_sha256":TOKENIZER,"count_sha256":sha(root/"count-train.npz"),
                                    "sources":sources})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for item in ("root","old","opened","other_books"):
        p.add_argument(item,type=Path)
    a=p.parse_args()
    build(a.root,a.old,a.opened,a.other_books)

"""Extract semantic and temporal features for sparse whole-article mention windows."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from paragraph_format import YEARS, question, time_endpoints


def blank_years(text,a,b):
    chars=list(text)
    for m in YEARS.finditer(text):
        if m.end()<=a or m.start()>=b:
            chars[m.start():m.end()]=" "*(m.end()-m.start())
    return "".join(chars)


def dates(text,a,b,left,right,bounds):
    overlaps=[]; proximity=[]
    for m in YEARS.finditer(text,left,right):
        if m.end()>a and m.start()<b:
            continue
        gap=min(abs(m.start()-b),abs(a-m.end()))
        d=max(bounds[0]-int(m[0]),int(m[0])-bounds[1],0)
        strength=1/(1+gap/36)
        if d==0:
            overlaps.append(strength)
        proximity.append(strength/(1+d))
    return max(overlaps, default=0),max(proximity,default=0)


def inferred_scores(model,tok,qa_pairs,device):
    scores=[]; valid=[]
    for base in range(0,len(qa_pairs),48):
        batch=qa_pairs[base:base+48]
        tokens=tok([r[0] for r in batch],[r[1] for r in batch],padding=True,max_length=256,
                   truncation="only_second",return_offsets_mapping=True,return_tensors="pt")
        offsets=tokens.pop("offset_mapping").numpy()
        segments=tokens["token_type_ids"].numpy()
        with torch.inference_mode():
            out=model(**{k:v.to(device) for k,v in tokens.items()})
        start,end=out.start_logits.cpu().numpy(),out.end_logits.cpu().numpy()
        for i,(_,_,a,b) in enumerate(batch):
            use=(segments[i]==1)&(offsets[i,:,1]>a)&(offsets[i,:,0]<b)
            idx=np.flatnonzero(use)
            seen=bool(len(idx) and offsets[i,idx[0],0]<=a and offsets[i,idx[-1],1]>=b)
            score=(start[i,idx[0]]+end[i,idx[-1]]-start[i,0]-end[i,0])/10 if seen else -1e4
            scores.append(float(score))
            valid.append(seen)
    return np.array(scores),np.array(valid)


def disjoint(w,z):
    p,a,b=w[7]
    q,c,d=z[7]
    return p!=q or b+70<=c-70 or d+70<=a-70


def pick_swaps(row):
    windows=row["windows"]
    for c in (0,1):
        bounds=time_endpoints(row["bounds"][c])
        pool=[i for i,w in enumerate(windows) if w[0]==c and w[8]]
        for i,j in itertools.combinations(pool,2):
            a,b=windows[i],windows[j]
            if a[9]==b[9] or not disjoint(a,b) or not set(a[8]).isdisjoint(b[8]):
                continue
            gold=a if a[9] else b
            if not any(bounds[0]<=y<=bounds[1] for y in gold[8]):
                continue
            sham=(-1,-1)
            rest=[k for k in pool if k not in (i,j) and not windows[k][9]]
            for k,l in itertools.combinations(rest,2):
                if disjoint(windows[k],windows[l]) and set(windows[k][8]).isdisjoint(windows[l][8]):
                    sham=(k,l)
                    break
            return (i,j),sham
    return (-1,-1),(-1,-1)


def encode(roster,templates,model_dir,device,root,split):
    tokenizer=AutoTokenizer.from_pretrained(model_dir,use_fast=True,local_files_only=True)
    model=AutoModelForQuestionAnswering.from_pretrained(model_dir,use_safetensors=True,
                                                          local_files_only=True).eval().to(device)
    semantic=[]; date_questions=[]
    for row in roster:
        subject=unquote(row["article"].split("/wiki/",1)[-1]).replace("_"," ")
        role=templates[row["type"]]["meaning"]
        relation_q=f"What was the {role} of {subject}?"
        queries=[question(row["article"],row["type"],bounds,templates) for bounds in row["bounds"]]
        if any("$" in q for q in queries):
            raise ValueError("unresolved query placeholder")
        if queries[0] == queries[1]:
            raise ValueError("identical interval queries")
        for w in row["windows"]:
            _,text,a,b,*_=w
            semantic.append((relation_q,blank_years(text,a,b),a,b))
            date_questions.extend((q,text,a,b) for q in queries)
    semantic_s,semantic_valid=inferred_scores(model,tokenizer,semantic,device)
    raw_s,raw_valid=inferred_scores(model,tokenizer,date_questions,device)
    raw_s=raw_s.reshape(-1,2)
    raw_valid=raw_valid.reshape(-1,2)
    width=max(len(r["windows"]) for r in roster)
    x=np.zeros((2*len(roster),width,4))
    options=np.full((2*len(roster),width),-1)
    gold=np.zeros((2*len(roster),width),dtype=bool)
    oracle=gold.copy(); valid=gold.copy()
    raw=np.full((2*len(roster),width),-1e4)
    missing=Counter()
    swaps=[]; sham=[]
    cursor=0
    for i,row in enumerate(roster):
        swaps_row,sham_row=pick_swaps(row)
        swaps.append(swaps_row);sham.append(sham_row)
        for j,w in enumerate(row["windows"]):
            c,text,a,b,left,right,pos,_,_,annotated=w
            semantic_score=semantic_s[cursor]
            for d,bounds in enumerate(row["bounds"]):
                k=2*i+d
                t1,t2=dates(text,a,b,left,right,time_endpoints(bounds))
                options[k,j]=c
                gold[k,j]=annotated and c==d
                oracle[k,j]=annotated
                valid[k,j]=semantic_valid[cursor] and raw_valid[cursor,d]
                raw[k,j]=raw_s[cursor,d]
                x[k,j]=(semantic_score,t1,t2,pos)
                if not valid[k,j]:
                    missing["unaligned_mention_rows"]+=1
                    missing["unaligned_annotated_rows"]+=bool(gold[k,j])
            cursor+=1
    if not np.all((gold&valid).any(axis=1)):
        missing["queries_with_no_aligned_anchor"]=int(np.sum(~(gold&valid).any(axis=1)))
    target=root/f"{split}.npz"
    np.savez_compressed(target,x=x,raw=raw,options=options,gold=gold,valid=valid,oracle=oracle,
                        meta=np.array([(i,side,0) for i in range(len(roster)) for side in (0,1)]),
                        swaps=np.array(swaps),sham=np.array(sham),
                        articles=np.array([r["article"] for r in roster]),
                        enriched=np.array([r["enriched"] for r in roster],dtype=bool))
    receipt={"pairs":len(roster),"mentions":len(semantic),"dated_inputs":len(date_questions),
             "max_mentions":width,"missing":dict(missing),"torch":torch.__version__,
             "sha256":hashlib.sha256(target.read_bytes()).hexdigest()}
    (root/f"{split}-encoder.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roster",type=Path)
    p.add_argument("relations",type=Path)
    p.add_argument("model",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("split",choices=("dev","train","test"))
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    if a.split=="test" and not (a.root/"seal.json").is_file():
        raise ValueError("held encoding requires seal")
    encode(json.loads(a.roster.read_text())[a.split],json.loads(a.relations.read_text()),
           a.model,torch.device(a.device),a.root,a.split)

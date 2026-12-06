"""Freeze public benchmark items and exclude exact training overlaps."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from bank import address
from prepare import KEY, TARGETS, WINDOW, sha_file

TASKS=("lambada","hellaswag","arc_easy")
SIZE=512
PADDING=50256


def read(path):
    return json.loads(path.read_text())


def cleaned(s):
    return re.sub(r" +"," ",re.sub(r"\[.*?\]","",s.strip().replace(" [title] ",". ")))


def format_row(task,row):
    if task=="lambada":
        prompt,word=row["text"].strip().rsplit(" ",1)
        return prompt, [word], 0
    if task=="arc_easy":
        choices=row["choices"]
        return f"Question: {row['question']}\nAnswer:",choices["text"],choices["label"].index(row["answerKey"])
    text=row["ctx_a"]+" "+row["ctx_b"].capitalize()
    return cleaned(row["activity_label"]+": "+text),[cleaned(x) for x in row["endings"]],int(row["label"])


def items(root,config,task,tokenizer):
    meta=config[task]
    file=root/"source"/meta["local"]
    assert sha_file(file)==meta["sha256"]
    if file.suffix==".jsonl":
        rows=[json.loads(x) for x in file.read_text().splitlines() if x.strip()]
    else:
        rows=pq.ParquetFile(file).read().to_pylist()
    permutation=sorted(range(len(rows)),key=lambda i:hashlib.sha256(f"kam-220913:{task}:{i}".encode()).digest())
    result=[]
    for i in permutation:
        prompt,choices,gold=format_row(task,rows[i])
        prefix=tokenizer.encode(prompt.rstrip(),add_special_tokens=False).ids
        enc=[tokenizer.encode(prompt.rstrip()+" "+a.lstrip(),add_special_tokens=False).ids for a in choices]
        if not prefix or any(x[:len(prefix)]!=prefix or not 0<len(x)-len(prefix)<=TARGETS for x in enc):
            continue
        if len(prefix)>WINDOW-TARGETS:
            raise ValueError((task,i,len(prefix)))
        result.append((i,gold,len(prefix),[np.asarray(x,dtype="<u2") for x in enc],[len(c.strip()) for c in choices]))
        if len(result)==min(len(rows),SIZE*2):
            break
    assert len(result)>=SIZE
    return result,len(rows)


def keys(v):
    if len(v)<KEY:
        return ()
    return tuple(x.tobytes() for x in np.lib.stride_tricks.sliding_window_view(v,KEY))


def shared(packets,training,exe):
    candidates={x for rows in packets.values() for _,_,_,options,_ in rows for ids in options for x in keys(ids)}
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td)
        a,b,c=(temp/k for k in ("queries","train","blocked"))
        a.write_bytes(b"".join(sorted(candidates)))
        with np.load(training,allow_pickle=False) as z:
            b.write_bytes(z["tokens"].astype("<u2",copy=False).tobytes())
        response=subprocess.run([exe,a,b,c],check=True,text=True,capture_output=True)
        n,total,overlap=map(int,response.stdout.split())
        assert total==len(candidates)
        blob=c.read_bytes()
        assert len(blob)==overlap*2*KEY
        exact={blob[i:i+2*KEY] for i in range(0,len(blob),2*KEY)}
    return exact,dict(train_offsets=n,candidate_prefixes=total,exact_overlaps=overlap)


def assemble(seq,prefix):
    start=WINDOW-TARGETS-prefix
    count=len(seq)-prefix
    raw=np.full(WINDOW,PADDING,dtype="<u2")
    raw[start:start+len(seq)]=seq
    tmp=raw.copy()
    # Distinct out-of-vocabulary placeholders prevent even a short exact
    # suffix from matching artificial padding at another position.
    tmp[:start]=65535-np.arange(start,dtype=np.uint16)
    b=address(tmp)
    d=b[...,1]
    pos=b[...,0]
    legal=(d>0)&(pos-d>=start)
    time=np.arange(WINDOW-TARGETS,WINDOW)[:,None]
    # The trained source score needs sixteen actual tokens before a far record.
    legal&=((time-pos)<=128)|(pos-start>=16)
    return raw,np.where(legal[:,:,None],b,0),start,count


def main(root,model_root):
    config=read(root/"BENCHMARK_LOCK.json")
    tokenizer=model_root/"tokenizer.json"
    tok=Tokenizer.from_file(str(tokenizer))
    stamp=read(model_root/"tape"/"receipt.json")
    assert stamp["tokenizer_bytes"]==sha_file(tokenizer)
    files={}
    census={}
    for task in TASKS:
        files[task],census[task]=items(root,config,task,tok)
    training=model_root/"tape"/"train.npz"
    assert sha_file(training)==stamp["roles"]["train"]["sha256"]
    rejected,overlap=shared(files,training,model_root/"exact_audit")
    result={}
    for task,data in files.items():
        arrays=[[],[],[],[],[],[],[],[]]
        kept=0
        excluded=0
        no_long=0
        for i,gold,prefix,enc,char_len in data:
            if any(not rejected.isdisjoint(keys(x)) for x in enc):
                excluded+=1
                continue
            no_long+=int(not any(len(option)>=KEY for option in enc))
            for option,seq in enumerate(enc):
                item=assemble(seq,prefix)
                for arr,value in zip(arrays,(*item,i,option,gold,char_len[option]),strict=True):
                    arr.append(value)
            kept+=1
            if kept==SIZE:
                break
        assert kept==SIZE
        path=root/f"{task}.npz"
        name=("raw","bank","start","count","item","option","gold","length")
        np.savez(path,**dict(zip(name,arrays,strict=True)))
        result[task]=dict(sha256=sha_file(path),items=kept,source_items=census[task],
          eligible_options=len(arrays[0]),excluded_overlap=excluded,no_32_token_string=no_long)
    output=dict(dataset=sha_file(root/"BENCHMARK_LOCK.json"),tape=sha_file(model_root/"tape"/"receipt.json"),
                tokenizer=sha_file(tokenizer),audit=overlap,tasks=result)
    (root/"receipt.json").write_text(json.dumps(output,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("model",type=Path)
    a=p.parse_args()
    main(a.root,a.model)

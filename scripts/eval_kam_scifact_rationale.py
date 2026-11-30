#!/usr/bin/env python3
"""Separate scientific stance reading from finding annotated rationale sentences."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from tarfile import open as tar_open
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_scifact_verification import DEVICE, LABELS, OPTIONS, ORDERS, RUNS, SOURCE, source_data
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL="kam-scifact-position-matched-rationale-v1"
VIEWS=("full","rationale-only","witness-mask","sham-mask")
BATCH=24
SHARDS=2
LAYOUTS=tuple(product(VIEWS,range(len(ORDERS))))


def sham_positions(mask, nonrationale, original, sentinel):
    available={i for sentence in nonrationale for i in sentence if original[i]!=sentinel}
    if len(available)<len(mask):
        return None
    picked=[]
    for place in mask:
        alternative=min(available,key=lambda j:(abs(j-place),j))
        picked.append(alternative)
        available.remove(alternative)
    return sorted(picked)


def format_prompt(codec, claim, title, abstract, order):
    labels="\n".join(f"{slot}. {OPTIONS[j]}" for slot,j in zip("ABC",order,strict=True))
    prompt=("Assess the scientific claim against the supplied abstract. Use only that abstract. "
       "An abstract about a different population or outcome may provide insufficient evidence. "
       f"Reply with just A, B, or C.\n\nClaim: {claim}\n\nTitle: {title}\nAbstract:\n{abstract}"
       f"\n\n{labels}\n\nChoice:")
    return codec.apply_chat_template([{"role":"user","content":prompt}],add_generation_prompt=True,tokenize=False)


def prepare(work, root, previous):
    from prepare_kam_long_sparse import load_locked_tokenizer

    source=work/"data.tar.gz"
    docs,claims,_=source_data(source)
    ranking=read(previous)
    assert ranking["publisher_sha256"]==SOURCE
    assert [r["id"] for r in claims]==[r["id"] for r in ranking["claims"]]
    with tar_open(source,"r:gz") as tar:
        archive={r["id"]:r for r in map(json.loads,tar.extractfile("data/claims_dev.jsonl"))}
    codec,token_file=load_locked_tokenizer(root)
    sent_mask=codec.encode(" …",add_special_tokens=False)
    assert len(sent_mask)==1
    available,public,unmatched=[],[],[]
    for row in claims:
        if not row["annotated"]:
            continue
        selected=None
        for doc in sorted(row["annotated"],key=lambda i:stable(PROTOCOL+str(row["id"])+str(i))):
            source_doc=docs[doc]
            title=source_doc["title"]
            sentences=source_doc["abstract"]
            targets=[sorted(e["sentences"]) for e in archive[row["id"]]["evidence"][str(doc)]]
            all_rationales=set(sum(targets,[]))
            first=min(targets,key=lambda path:(len(path),path))
            abstract="\n".join(sentences)
            plain=format_prompt(codec,row["claim"],title,abstract,ORDERS[0])
            prefix=f"Title: {title}\nAbstract:\n"
            origin=plain.index(prefix)+len(prefix)
            assert plain[origin:origin+len(abstract)]==abstract
            encoded=codec(plain,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            offsets=encoded["offset_mapping"]
            placed=[]
            begin=origin
            for text in sentences:
                end=begin+len(text)
                tokens=[i for i,(a,b) in enumerate(offsets) if a<b and begin<=(a+b-1)//2<end]
                assert not tokens or tokens==list(range(tokens[0],tokens[-1]+1))
                placed.append(tokens)
                begin=end+1
            original=encoded["input_ids"]
            mask=sorted({p for i in all_rationales for p in placed[i] if original[p]!=sent_mask[0]})
            assert mask
            allowed=[line for i,line in enumerate(placed) if i not in all_rationales]
            neutral=sham_positions(mask,allowed,original,sent_mask[0])
            if neutral is not None:
                selected=(doc,plain,origin,first,mask,neutral,abstract,title,sentences)
                break
        if selected is None:
            unmatched.append(row["id"])
            continue
        doc,plain,origin,first,mask,neutral,abstract,title,sentences=selected
        assert not set(mask).intersection(neutral)
        only="\n".join(sentences[i] for i in first)
        presented={}
        for turn,order in enumerate(ORDERS):
            full=codec.encode(format_prompt(codec,row["claim"],title,abstract,order),add_special_tokens=False,
                              verbose=False)
            short=codec.encode(format_prompt(codec,row["claim"],title,only,order),add_special_tokens=False,verbose=False)
            if turn==0:
                current=full
            else:
                assert full[:max(mask+neutral)+1]==current[:max(mask+neutral)+1]
            presented["full",turn]=full
            presented["rationale-only",turn]=short
            for name,positions in (("witness-mask",mask),("sham-mask",neutral)):
                changed=full.copy()
                for pos in positions:
                    changed[pos]=sent_mask[0]
                assert len(changed)==len(full)
                assert {k for k,(a,b) in enumerate(zip(changed,full,strict=True)) if a!=b}==set(positions)
                presented[name,turn]=changed
        expected=row["annotated"][doc]
        assert expected==row["truth"]
        view=[presented[key] for key in LAYOUTS]
        available.append({"id":row["id"],"doc":doc,"truth":expected,"inputs":view})
        public.append({"id":row["id"],"doc":doc,"truth":expected,"rationale_sentences":first,
            "masked_witness_tokens":len(mask),"masked_sham_tokens":len(neutral),
            "mean_sham_displacement_tokens":float(np.mean(np.abs(np.array(neutral)-np.array(mask)))),
            "tokens":list(map(len,view)),"digest":keyed(view)})
    assert len(available)>=140 and len({r["doc"] for r in public})>=110, (len(available),len({r["doc"] for r in public}))
    raw=work/"rationale-inputs.json"
    write_json(raw,available)
    write_json(work/"rationale-manifest.json",{"protocol":PROTOCOL,"publisher_sha256":SOURCE,
        "prior_pool_sha256":digest(previous),"input_sha256":digest(raw),"tokenizer_sha256":digest(token_file),
        "views":VIEWS,"registered_arms":RUNS,"layout":LAYOUTS,"cases":public,"excluded":unmatched,
        "checkpoint_pins":ranking["adapter_pins"]})


def run(work, root, index, shard):
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import next_logits,pad
    from kam_adapter_preservation import key

    assert torch.cuda.get_device_name()==DEVICE
    path=work/"rationale-manifest.json"
    spec=read(path)
    raw=work/"rationale-inputs.json"
    assert spec["protocol"]==PROTOCOL and digest(raw)==spec["input_sha256"]
    assert digest(root/"model"/"tokenizer.json")==spec["tokenizer_sha256"]
    cases=read(raw)
    items=spec["cases"]
    assert [r["id"] for r in cases]==[r["id"] for r in items]
    subset=[r for i,r in enumerate(cases) if i%SHARDS==shard]
    for row,meta in zip(subset,items[shard::SHARDS],strict=True):
        assert keyed(row["inputs"])==meta["digest"]
    seed,recipe,arm=RUNS[index]
    model,codec,stack,loaded=load_checkpoint(root,seed,recipe,arm)
    if arm!="pretrained":
        assert loaded["adapter_sha256"]==spec["checkpoint_pins"][key(seed,recipe,arm)]["adapter_sha256"]
    tokens=[codec.encode(c,add_special_tokens=False) for c in "ABC"]
    assert all(len(x)==1 for x in tokens) and len({x[0] for x in tokens})==3
    basis=model.lm_head.weight.index_select(0,torch.tensor([e[0] for e in tokens],device="cuda"))
    pack=[(i,j,x) for i,row in enumerate(subset) for j,x in enumerate(row["inputs"])]
    pack.sort(key=lambda a:(len(a[-1]),a[0],a[1]))
    logits=np.empty((len(subset),len(LAYOUTS),3))
    times=[]
    for at in range(0,len(pack),BATCH):
        now=pack[at:at+BATCH]
        ids,mask=pad([x[-1] for x in now],codec.pad_token_id)
        if at==0:
            next_logits(model,stack,ids,mask,projection=basis)
        torch.cuda.synchronize()
        t=perf_counter()
        out=next_logits(model,stack,ids,mask,projection=basis)[0].tolist()
        times.append({"time_seconds":perf_counter()-t,"width":ids.size(1),"rows":len(now)})
        for (i,j,_),scores in zip(now,out,strict=True):
            logits[i,j,list(ORDERS[LAYOUTS[j][1]])]=scores
    assert np.isfinite(logits).all()
    write_json(work/f"scifact-rationale-reader-{index}-{shard}.json",{"protocol":PROTOCOL,"gpu":DEVICE,
        "index":index,"shard":shard,"seed":seed,"arm":arm,"recipe":recipe,"manifest_sha256":digest(path),
        "source_sha256":digest(Path(__file__)),"adapter_sha256":loaded["adapter_sha256"],"timing":times,
        "cases":[{"id":r["id"],"score":v.tolist()} for r,v in zip(subset,logits,strict=True)]})


def summary(work):
    from eval_kam_longbench_multifield import document_ci

    path=work/"rationale-manifest.json"
    spec=read(path)
    assert spec["protocol"]==PROTOCOL
    arr=spec["cases"]
    stage=defaultdict(list)
    raw={path.stem:digest(path)}
    sources=set()
    for index,(seed,recipe,arm) in enumerate(RUNS):
        values=np.empty((len(arr),len(LAYOUTS),3))
        for shard in range(SHARDS):
            file=work/f"scifact-rationale-reader-{index}-{shard}.json"
            data=read(file)
            assert (data["index"],data["shard"],data["seed"],data["recipe"],data["arm"])==(index,shard,seed,recipe,arm)
            assert data["protocol"]==PROTOCOL and data["gpu"]==DEVICE and data["manifest_sha256"]==digest(path)
            sources.add(data["source_sha256"])
            assert [r["id"] for r in data["cases"]]==[c["id"] for c in arr[shard::SHARDS]]
            values[shard::SHARDS]=[r["score"] for r in data["cases"]]
            raw[file.stem]=digest(file)
        stage[arm].append(values.reshape(len(arr),len(VIEWS),len(ORDERS),3).mean(axis=2))
    assert len(sources)==1
    target=np.array([LABELS.index(r["truth"]) for r in arr])
    docs=np.array([r["doc"] for r in arr])
    metrics={}
    for arm,mat in stage.items():
        values=np.stack(mat)
        truth=np.broadcast_to(target[None,:,None,None],(*values.shape[:-1],1))
        given=np.take_along_axis(values,truth,axis=-1)[...,0]
        all_other=np.where(np.arange(3)==truth,-np.inf,values)
        margin=given-np.logaddexp.reduce(all_other,axis=-1)
        correct=given>all_other.max(axis=-1)
        never=values[...,2]>values[...,:2].max(axis=-1)
        computed={}
        for label,keep in (("all",np.ones(len(arr),dtype=bool)),("support",target==0),("contradict",target==1)):
            mask=keep.astype(bool)
            computed[label]={"n":int(mask.sum()),"views":{view:{
                "stance_accuracy":document_ci(correct[:,mask,i],docs[mask]),
                "insufficient_evidence":document_ci(never[:,mask,i],docs[mask])} for i,view in enumerate(VIEWS)},
                "sham_minus_witness_gold_logodds":document_ci(
                    (margin[:,mask,VIEWS.index("sham-mask")]-margin[:,mask,VIEWS.index("witness-mask")]),docs[mask]),
                "rationale_minus_full_stance":document_ci(
                    correct[:,mask,VIEWS.index("rationale-only")].astype(float)-correct[:,mask,VIEWS.index("full")],docs[mask])}
        metrics[arm]=computed
    effects=[metrics[k]["all"]["sham_minus_witness_gold_logodds"] for k in ("kam","dot")]
    return {"protocol":PROTOCOL,"raw_sha256":raw,"claims":len(arr),"distinct_abstracts":len(set(docs)),
        "results":metrics,"position_matched_effect_gate":all(x["mean"]>=.20 and
          x["ci95_document"][0]>0 for x in effects)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    stages=p.add_subparsers(dest="stage",required=True)
    for mode,fields in (("prepare",("work","root","past")),("run",("work","root")),("summary",("work","output"))):
        cmd=stages.add_parser(mode)
        for field in fields:
            cmd.add_argument(field,type=Path)
        if mode=="run":
            cmd.add_argument("--index",type=int,required=True,choices=range(len(RUNS)))
            cmd.add_argument("--shard",type=int,required=True,choices=range(SHARDS))
    a=p.parse_args()
    if a.stage=="prepare":
        prepare(a.work,a.root,a.past)
    elif a.stage=="run":
        run(a.work,a.root,a.index,a.shard)
    else:
        write_json(a.output,summary(a.work))

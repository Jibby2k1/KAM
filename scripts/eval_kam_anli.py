#!/usr/bin/env python3
"""Compare matched adapters on the three complete Adversarial NLI test rounds."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_scifact_verification import ORDERS, RUNS
from kam_adapter_preservation import key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL="kam-adversarial-nli-three-rounds-v1"
GPU="NVIDIA L4"
SOURCE="e5c058f2bb4e6190b0651badca2c590e45db95248f8b28cde674615ee40820bf"
VOTES="6d1c595d4a2860c158aac1e6b5b116355c13eeeb96de6af05675097a3aa2a9eb"
LABELS="ecn"
NAMES=("entailment","contradiction","neutral")
DESCRIPTIONS=("The premise entails the hypothesis.","The premise contradicts the hypothesis.",
              "The premise leaves the hypothesis undetermined.")
COUNTS=(1000,1000,1200)
TOKEN_BUDGET=8192


def freeze(work,root,pins):
    from prepare_kam_long_sparse import load_locked_tokenizer

    dataset=work/"anli_v1.0.zip"
    votes=work/"verifier_labels_R1-3.jsonl"
    assert digest(dataset)==SOURCE and digest(votes)==VOTES
    with votes.open() as stream:
        verification={r["uid"]:r["verifier labels"] for r in map(json.loads,stream)}
    tokenizer,tok_path=load_locked_tokenizer(root)
    checkpoint_lock=read(pins)
    assert checkpoint_lock["tokenizer_sha256"]==digest(tok_path)
    seen=set()
    public,material=[],[]
    with ZipFile(dataset) as package:
        for round_,expected in enumerate(COUNTS,1):
            path=f"anli_v1.0/R{round_}/test.jsonl"
            with package.open(path) as src:
                examples=list(map(json.loads,src))
            assert len(examples)==expected
            for row in examples:
                ident=row["uid"]
                assert ident not in seen
                seen.add(ident)
                label=LABELS.index(row["label"])
                agreement=verification[ident]
                assert 2<=len(agreement)<=3 and all(v in LABELS for v in agreement)
                modes=("full","hypothesis-only") if round_==3 else ("full",)
                encoded=[]
                for mode in modes:
                    premise=row["context"] if mode=="full" else "[premise withheld]"
                    for order in ORDERS:
                        options="\n".join(f"{letter}. {DESCRIPTIONS[which]}" for letter,which in zip("ABC",order,strict=True))
                        prompt=("Treat the supplied premise as true. Determine what follows for the hypothesis, using "
                                "the supplied premise. Reply with just A, B, or C."
                                f"\n\nPremise:\n{premise}\n\nHypothesis:\n{row['hypothesis']}\n\n{options}\n\nChoice:")
                        text=tokenizer.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,
                                                           add_generation_prompt=True)
                        tokens=tokenizer.encode(text,add_special_tokens=False,verbose=False)
                        assert len(tokens)<=1024,(ident,len(tokens))
                        encoded.append(tokens)
                material.append({"id":ident,"prompts":encoded})
                public.append({"id":ident,"round":round_,"label":label,"genre":row["genre"],
                    "supporting_votes":agreement.count(row["label"]),"votes":len(agreement),
                    "premise_hash":stable(" ".join(row["context"].casefold().split())),
                    "widths":list(map(len,encoded)),"digest":keyed(encoded)})
    assert len(seen)==sum(COUNTS) and len({r["premise_hash"] for r in public})>=2500
    raw=work/"anli-inputs.json"
    write_json(raw,material)
    write_json(work/"anli-manifest.json",{"protocol":PROTOCOL,"publisher_sha256":SOURCE,"verifier_votes_sha256":VOTES,
        "model":checkpoint_lock["model"],"parent_wikitext_lock_sha256":digest(pins),"cases":public,"orders":ORDERS,
        "tokenizer_sha256":digest(tok_path),"checkpoint_lock":checkpoint_lock["checkpoint_lock"],"inputs_sha256":digest(raw)})


def batches(rows):
    rows.sort(key=lambda entry:(-len(entry[-1]),entry[0],entry[1]))
    start=0
    while start<len(rows):
        width=len(rows[start][-1])
        count=min(64,TOKEN_BUDGET//width)
        assert count>=1
        yield rows[start:start+count]
        start+=count


def score(work,root,index):
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import next_logits,pad
    from kam_adapter_preservation import model_identity

    path=work/"anli-manifest.json"
    spec=read(path)
    payload=work/"anli-inputs.json"
    assert spec["protocol"]==PROTOCOL and spec["inputs_sha256"]==digest(payload)
    assert tuple(map(tuple,spec["orders"]))==tuple(map(tuple,ORDERS))
    assert spec["tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    assert spec["model"]==list(model_identity(root)[:2]) and torch.cuda.get_device_name()==GPU
    meta=spec["cases"]
    material=read(payload)
    seed,recipe,arm=RUNS[index]
    model,codec,stack,loaded=load_checkpoint(root,seed,recipe,arm)
    if arm!="pretrained":
        assert loaded["adapter_sha256"]==spec["checkpoint_lock"][f"{seed}-{arm}"]["checkpoint_sha256"]
    choices=[codec.encode(c,add_special_tokens=False) for c in "ABC"]
    assert all(len(c)==1 for c in choices) and len({c[0] for c in choices})==3
    assert model.lm_head.bias is None
    basis=model.lm_head.weight.index_select(0,torch.tensor([c[0] for c in choices],device="cuda"))
    plan=[]
    logits=[]
    for i,(row,locked) in enumerate(zip(material,meta,strict=True)):
        assert row["id"]==locked["id"] and keyed(row["prompts"])==locked["digest"]
        assert len(row["prompts"])==(6 if locked["round"]==3 else 3)
        logits.append(np.full((len(row["prompts"]),3),np.nan))
        plan.extend((i,j,line) for j,line in enumerate(row["prompts"]))
    loaded_batches=[]
    for k,group in enumerate(batches(plan)):
        ids,mask=pad([r[-1] for r in group],codec.pad_token_id)
        assert ids.numel()<=TOKEN_BUDGET
        if k==0:
            next_logits(model,stack,ids,mask,projection=basis)
        torch.cuda.synchronize()
        t=perf_counter()
        outputs=next_logits(model,stack,ids,mask,projection=basis)[0].tolist()
        loaded_batches.append({"seconds":perf_counter()-t,"rows":len(group),"padded_width":ids.size(1)})
        for (i,j,_),out in zip(group,outputs,strict=True):
            logits[i][j,list(ORDERS[j%3])]=out
    assert all(np.isfinite(r).all() for r in logits)
    write_json(work/f"anli-reader-{index}.json",{"protocol":PROTOCOL,"gpu":GPU,"index":index,"seed":seed,
        "recipe":recipe,"arm":arm,"adapter_sha256":loaded["adapter_sha256"],"manifest_sha256":digest(path),
        "source_sha256":digest(Path(__file__)),"batches":loaded_batches,
        "logits":[{"id":m["id"],"canonical":v.tolist()} for m,v in zip(meta,logits,strict=True)]})


def observations(scores, labels):
    equiv=scores==scores.max(axis=-1,keepdims=True)
    predicted=np.where(equiv.sum(axis=-1)==1,np.argmax(scores,axis=-1),-1)
    compared=predicted==labels[None,:]
    den=np.logaddexp.reduce(scores,axis=-1)
    chosen=np.take_along_axis(scores,np.broadcast_to(labels[None,:,None],(*scores.shape[:-1],1)),axis=-1)[...,0]
    likelihood=chosen-den
    f1=[]
    for j in range(3):
        hits=np.sum((predicted==j)&compared,axis=1)
        size=np.sum(predicted==j,axis=1)+np.sum(labels==j)
        f1.append(float(np.divide(2*hits,size,out=np.zeros_like(hits,dtype=float),where=size>0).mean()))
    return {"accuracy":float(compared.mean()),"accuracy_by_seed":compared.mean(axis=1).tolist(),
            "negative_log_likelihood":float(-likelihood.mean()),"macro_f1":float(np.mean(f1)),
            "f1_by_label":dict(zip(NAMES,f1,strict=True)),"ties":int((predicted<0).sum())},compared,likelihood


def summary(work):
    from eval_kam_longbench_multifield import document_ci

    path=work/"anli-manifest.json"
    spec=read(path)
    assert spec["protocol"]==PROTOCOL
    meta=spec["cases"]
    raw={path.stem:digest(path)}
    arrays=defaultdict(list)
    hypothesis=defaultdict(list)
    speed=defaultdict(list)
    for index,(seed,recipe,arm) in enumerate(RUNS):
        path=work/f"anli-reader-{index}.json"
        d=read(path)
        assert (d["protocol"],d["gpu"],d["seed"],d["recipe"],d["arm"],d["index"])==(PROTOCOL,GPU,seed,recipe,arm,index)
        assert d["manifest_sha256"]==raw["anli-manifest"] and d["source_sha256"]==digest(Path(__file__))
        v=d["logits"]
        assert [r["id"] for r in v]==[m["id"] for m in meta]
        assert [len(r["canonical"]) for r in v]==[3+3*(m["round"]==3) for m in meta]
        expected=spec["checkpoint_lock"].get(f"{seed}-{arm}")
        assert d["adapter_sha256"]==(expected["checkpoint_sha256"] if expected else None)
        arrays[arm].append(np.asarray([r["canonical"][:3] for r in v]))
        hypothesis[arm].append(np.asarray([r["canonical"][3:] for r in v if len(r["canonical"])==6]))
        speed[arm].append(sum(b["rows"] for b in d["batches"])/sum(b["seconds"] for b in d["batches"]))
        raw[path.stem]=digest(path)
    labels=np.asarray([r["label"] for r in meta])
    rounds=np.asarray([r["round"] for r in meta])
    premises=np.asarray([r["premise_hash"] for r in meta])
    unanimous=np.asarray([r["supporting_votes"]==r["votes"] for r in meta])
    genres=np.asarray([r["genre"] for r in meta])
    r3=rounds==3
    report={}
    cohorts=[("all",np.ones(len(meta),dtype=bool)),*((f"round-{j}",rounds==j) for j in (1,2,3)),
           ("round-3-unanimous",r3&unanimous),("round-3-disputed",r3&~unanimous)]
    cohorts.extend((f"round-3-genre-{genre}",r3&(genres==genre)) for genre,n in sorted(Counter(genres[r3]).items()) if n>=100)
    for name,keep in cohorts:
        selected=labels[keep]
        paired={}
        rows={}
        for arm,observed in arrays.items():
            v=np.asarray(observed)[:,keep]
            pooled,win,ll=observations(v.mean(axis=2),selected)
            first,_,_=observations(v[:,:,0],selected)
            modes={"first":first,"pooled":pooled}
            modes["strict_all_orders_accuracy"]=float(np.logical_and.reduce(
                [observations(v[:,:,i],selected)[1] for i in range(3)]).mean())
            rows[arm]=modes
            if arm in ("kam","dot"):
                paired[arm]=win.astype(float)
            if name=="round-3":
                withheld=np.asarray(hypothesis[arm]).mean(axis=2)
                hyp,_,hyp_ll=observations(withheld,selected)
                modes["hypothesis_only"]=hyp
                modes["matched_context_gold_logprob_gain"]=document_ci(ll-hyp_ll,premises[keep])
        effect=document_ci(paired["kam"]-paired["dot"],premises[keep])
        report[name]={"n":int(keep.sum()),"premises":len(set(premises[keep])),"models":rows,"kam_minus_dot":effect}
    primary=report["round-3"]["kam_minus_dot"]
    return {"protocol":PROTOCOL,"raw_sha256":raw,"report":report,"throughput_presentations_per_sec":dict(speed),
            "primary_gate":primary["mean"]>=.02 and primary["ci95_document"][0]>0 and
                sum(v>0 for v in primary["by_seed"])>=2}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest="stage",required=True)
    for mode,fields in (("freeze",("work","root","pins")),("score",("work","root")),("summary",("work","output"))):
        cmd=stages.add_parser(mode)
        for field in fields:
            cmd.add_argument(field,type=Path)
        if mode=="score":
            cmd.add_argument("index",type=int,choices=range(len(RUNS)))
    args=cli.parse_args()
    if args.stage=="freeze":
        freeze(args.work,args.root,args.pins)
    elif args.stage=="score":
        score(args.work,args.root,args.index)
    else:
        write_json(args.output,summary(args.work))

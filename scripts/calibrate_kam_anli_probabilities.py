#!/usr/bin/env python3
"""Use disjoint ANLI development premises to calibrate frozen test logits."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_kam_natural_data import digest, stable
from eval_kam_anli import DESCRIPTIONS, GPU, LABELS, ORDERS, PROTOCOL as READER, RUNS, SOURCE
from eval_kam_longbench_multifield import document_ci
from kam_math_kl_protocol import write_json
from prepare_kam_long_sparse import load_locked_tokenizer
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL="kam-anli-frozen-confidence-calibration-v1"
VIEWS=("full","hypothesis-only")
DEVELOPMENT_ROUNDS=(1,3)
INVERSE_LIMITS=(.0125,12.)


def freeze(work,root,source,test):
    assert digest(source)==SOURCE
    original=test/"anli-manifest.json"
    ref=read(original)
    tokenizer,tok=load_locked_tokenizer(root)
    assert ref["protocol"]==READER and ref["tokenizer_sha256"]==digest(tok)
    exclusion={r["premise_hash"] for r in ref["cases"]}
    excluded={}
    public=[]
    encoded=[]
    with ZipFile(source) as packet:
        for rd in DEVELOPMENT_ROUNDS:
            paths=f"anli_v1.0/R{rd}/dev.jsonl"
            with packet.open(paths) as stream:
                sample=list(map(json.loads,stream))
            excluded[str(rd)]=0
            for r in sample:
                key=stable(" ".join(r["context"].casefold().split()))
                if key in exclusion:
                    excluded[str(rd)]+=1
                    continue
                q=r["hypothesis"]
                options=(VIEWS if rd==3 else VIEWS[:1])
                docs=[]
                for pattern in options:
                    premise=r["context"] if pattern=="full" else "[premise withheld]"
                    for order in ORDERS:
                        labels="\n".join(f"{letter}. {DESCRIPTIONS[k]}" for letter,k in zip("ABC",order,strict=True))
                        task=("Treat the supplied premise as true. Determine what follows for the hypothesis, using "
                              "the supplied premise. Reply with just A, B, or C."
                              f"\n\nPremise:\n{premise}\n\nHypothesis:\n{q}\n\n{labels}\n\nChoice:")
                        text=tokenizer.apply_chat_template([{"role":"user","content":task}],tokenize=False,add_generation_prompt=True)
                        docs.append(tokenizer.encode(text,add_special_tokens=False,verbose=False))
                assert max(map(len,docs))<=1024
                encoded.append({"id":r["uid"],"prompts":docs})
                public.append({"id":r["uid"],"round":rd,"label":LABELS.index(r["label"]),"premise_hash":key,"digest":keyed(docs)})
    assert len({r["id"] for r in public})==len(public)
    assert all(sum(r["round"]==rd for r in public)>=650 for rd in DEVELOPMENT_ROUNDS)
    raw=work/"anli-inputs.json"
    write_json(raw,encoded)
    write_json(work/"anli-manifest.json",{"protocol":READER,"calibration_protocol":PROTOCOL,"target_manifest_sha256":digest(original),
        "tokenizer_sha256":digest(tok),"inputs_sha256":digest(raw),"source_sha256":SOURCE,"excluded_test_premises":excluded,
        "model":ref["model"],"cases":public,"orders":ref["orders"],"checkpoint_lock":ref["checkpoint_lock"]})


def collect(work):
    path=work/"anli-manifest.json"
    spec=read(path)
    parent=digest(path)
    meta=spec["cases"]
    raw={path.stem:parent}
    by_run=[]
    for index,(seed,recipe,arm) in enumerate(RUNS):
        receipts=work/f"anli-reader-{index}.json"
        result=read(receipts)
        assert (result["protocol"],result["gpu"],result["index"],result["seed"],result["arm"],result["recipe"])==(
            READER,GPU,index,seed,arm,recipe)
        assert result["manifest_sha256"]==parent
        assert [r["id"] for r in result["logits"]]==[r["id"] for r in meta]
        pin=spec["checkpoint_lock"].get(f"{seed}-{arm}")
        assert result["adapter_sha256"]==(pin["checkpoint_sha256"] if pin else None)
        scores={}
        for rd in sorted({m["round"] for m in meta}):
            select=[m["round"]==rd for m in meta]
            mat=np.asarray([r["canonical"] for q,r in zip(select,result["logits"],strict=True) if q])
            assert mat.shape==(sum(select),6 if rd==3 else 3,3) and np.isfinite(mat).all()
            ref=np.array([m["label"] for q,m in zip(select,meta,strict=True) if q])
            scores[(rd,"full")]=(mat[:,:3].mean(axis=1),ref)
            if rd==3:
                scores[(rd,"hypothesis-only")]=(mat[:,3:].mean(axis=1),ref)
        by_run.append(scores)
        raw[receipts.stem]=digest(receipts)
    return spec,raw,by_run


def gold_logloss(logits,truth,scale):
    from scipy.special import logsumexp

    values=scale*logits
    target=np.take_along_axis(values,truth[:,None],axis=1)[:,0]
    return logsumexp(values,axis=1)-target


def choose(work):
    from scipy.optimize import minimize_scalar

    spec,a,development=collect(work)
    assert spec["calibration_protocol"]==PROTOCOL
    fitted=[]
    for scores in development:
        selected={}
        for (round_,mode),(logits,truth) in scores.items():
            fit=minimize_scalar(lambda x:float(gold_logloss(logits,truth,x).mean()),bounds=INVERSE_LIMITS,
                                method="bounded",options={"xatol":1e-9})
            assert fit.success and INVERSE_LIMITS[0]<=fit.x<=INVERSE_LIMITS[1]
            selected[f"{round_}:{mode}"]={"scale":float(fit.x),"dev_nll":float(fit.fun),"examples":len(truth)}
        fitted.append(selected)
    write_json(work/"confidence-selection.json",{"protocol":PROTOCOL,"development_sha256":a,"target_manifest_sha256":spec["target_manifest_sha256"],
        "source_sha256":digest(Path(__file__)),"scale_limits":INVERSE_LIMITS,"fitted":fitted})


def metrics(scores,truth,scale):
    from scipy.special import softmax

    prob=softmax(scale*scores,axis=1)
    uniquely=(scores==scores.max(axis=1,keepdims=True)).sum(axis=1)==1
    correct=(scores.argmax(axis=1)==truth)&uniquely
    labels=np.eye(3)[truth]
    nll=gold_logloss(scores,truth,scale)
    brier=((prob-labels)**2).sum(axis=1)
    confidence=prob.max(axis=1)
    bins=np.minimum((10*confidence).astype(int),9)
    error=sum(abs(confidence[bins==b].sum()-correct[bins==b].sum()) for b in range(10))/len(truth)
    assert np.all(np.argmax(prob,axis=1)==np.argmax(scores,axis=1))
    return {"accuracy":float(correct.mean()),"ece_10_equal_width":float(error),"brier":float(brier.mean()),
            "nll":float(nll.mean()),"records_nll":nll,"records_brier":brier}


def summarize(dev,test,output):
    path=dev/"confidence-selection.json"
    selected=read(path)
    assert selected["protocol"]==PROTOCOL and selected["source_sha256"]==digest(Path(__file__))
    spec,test_sha,values=collect(test)
    assert selected["target_manifest_sha256"]==test_sha["anli-manifest"]
    premise=np.array([m["premise_hash"] for m in spec["cases"] if m["round"]==3])
    runs=defaultdict(list)
    for (_,_,arm),scores,scales in zip(RUNS,values,selected["fitted"],strict=True):
        outcomes={}
        for mode in VIEWS:
            logits,truth=scores[3,mode]
            tests={"raw":1.,"round3-dev":scales[f"3:{mode}"]["scale"]}
            if mode=="full":
                tests["round1-dev"]=scales["1:full"]["scale"]
            outcomes[mode]={key:metrics(logits,truth,factor) for key,factor in tests.items()}
        runs[arm].append(outcomes)
    report={}
    for arm,rows in runs.items():
        x={}
        for mode in VIEWS:
            x[mode]={}
            for strategy in rows[0][mode]:
                batch=[a[mode][strategy] for a in rows]
                x[mode][strategy]={name:float(np.mean([b[name] for b in batch]))
                                   for name in ("accuracy","ece_10_equal_width","brier","nll")}
                diff=[a[mode][strategy]["records_nll"]-a[mode]["raw"]["records_nll"] for a in rows]
                x[mode][strategy]["nll_change_vs_raw"]=document_ci(np.stack(diff),premise)
        x["context_nll_change"]={key:document_ci(np.stack([a["full"][key]["records_nll"]-
            a["hypothesis-only"][key]["records_nll"] for a in rows]),premise) for key in ("raw","round3-dev")}
        report[arm]=x
    raw={**selected["development_sha256"],path.stem:digest(path)}
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"frozen_test_sha256":test_sha,
        "cohort":len(premise),"report":report,"source_sha256":digest(Path(__file__))})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="stage",required=True)
    for mode,fields in (("freeze",("work","root","source","test")),("choose",("work",)),("summary",("work","test","output"))):
        sub=commands.add_parser(mode)
        for field in fields:
            sub.add_argument(field,type=Path)
    args=parser.parse_args()
    if args.stage=="freeze":
        freeze(args.work,args.root,args.source,args.test)
    elif args.stage=="choose":
        choose(args.work)
    else:
        summarize(args.work,args.test,args.output)

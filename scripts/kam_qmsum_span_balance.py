#!/usr/bin/env python3
"""Compare pooled and per-span retrieval losses under a fixed native chunk budget."""

import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, rank, stable, words
from eval_kam_qmsum_aspect_selection import split_aspects
from eval_kam_qmsum_evidence_budget import CHUNK, INCLUDE, ranges
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL="kam-qmsum-span-balance-v1"
SOURCE_COUNTS={"train":162,"val":35,"test":35}
SOURCES={"train":"55964a968e4b4c1c9da2434678f213f3b70c0c3d3cf609f5cd4ecd44cc8d2427",
    "val":"fc7444e241bdbe6997c01720d07f1a58b7357284acb73f909766e5a4700db49f",
    "test":"6bcd428211260ad2efae3af76cbaf6a7f5ae4bb5e1e59c45a4b8e89539cb9208"}
SPLITS=("fit","development","publisher-val","publisher-test")
PENALTIES=(.0002,.002,.02,.2)
FITTED=("pooled","balanced")
BASELINES=("lexical","frozen-e5","e5-aspects","oracle")
FEATURE_NAMES=("full-cosine","mean-aspect","max-aspect","min-aspect","bm25-rank",
               "lexical-coverage","position","edge-distance")
SOURCE=Path(__file__)


def prepare_cases(work,root):
    from prepare_kam_long_sparse import load_locked_tokenizer

    codec, token_lock = load_locked_tokenizer(root)
    sources={}
    meetings={}
    queries={}
    hashes={}
    exclusions=Counter()
    for split,source_sha in SOURCES.items():
        source=work/f"publisher-{split}.jsonl"
        assert digest(source)==source_sha
        with source.open() as stream:
            rows=list(map(json.loads,stream))
        assert len(rows)==SOURCE_COUNTS[split]
        sources[split]=[]
        for meeting in rows:
            transcript,ends=ranges(meeting["meeting_transcripts"])
            doc=stable(transcript)
            assert doc not in hashes
            hashes[doc]=split
            encoded=codec(transcript,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            ids=encoded["input_ids"]
            if len(ids)<10*CHUNK:
                exclusions[f"{split}-short-meeting"]+=1
                continue
            tokens=[ids[i:i+CHUNK] for i in range(0,len(ids)-CHUNK+1,CHUNK)]
            centers=np.asarray([bisect_right(ends,(a+b-1)//2) for a,b in encoded["offset_mapping"]])
            assert len(centers)==len(ids) and centers.max()<len(ends)
            pool=[]
            for q in meeting["specific_query_list"]:
                intervals=sorted((int(a),int(b)) for a,b in q["relevant_text_span"])
                assert all(0<=a<=b<len(ends) for a,b in intervals)
                if not intervals or any(b+2>=a for (_,b),(a,_) in zip(intervals[:-1],intervals[1:],strict=True)):
                    exclusions[f"{split}-invalid-span-geometry"]+=1
                    continue
                if split!="train" and len(intervals)<2:
                    continue
                mask=np.asarray([(centers>=a)&(centers<=b) for a,b in intervals],dtype=np.int64)
                mass=mask[:,:len(tokens)*CHUNK].reshape(len(intervals),len(tokens),CHUNK).sum(axis=2)
                lengths=mask.sum(axis=1)
                if np.any(mass.sum(axis=1)==0):
                    exclusions[f"{split}-span-after-last-complete-chunk"]+=1
                    continue
                assert np.all(lengths>0) and np.all(mass.sum(axis=1)<=lengths)
                ident=stable(doc+q["query"]+q["answer"])
                assert ident not in queries
                queries[ident]={"id":ident,"doc":doc,"query":q["query"],"answer":q["answer"],
                        "witness_counts":mass.tolist(),"witness_totals":lengths.tolist(),"spans":len(intervals)}
                pool.append(ident)
            if pool:
                meetings[doc]={"tokens":len(ids),"chunks":tokens}
                sources[split].append((doc,pool))
    native=sorted(sources["train"],key=lambda r:stable(PROTOCOL+":development:"+r[0]))
    by_label={choice:[doc for doc,qids in native if any(queries[q]["spans"]>1 for q in qids)==choice]
              for choice in (False,True)}
    dev=set(by_label[True][:12]+by_label[False][:20])
    assert len(dev)==32
    partition={"fit":[r for r in native if r[0] not in dev],"development":[r for r in native if r[0] in dev],
                "publisher-val":sources["val"],"publisher-test":sources["test"]}
    release={}
    for split,panel in partition.items():
        members={doc:meetings[doc] for doc,_ in panel}
        rows=[queries[qid] for _,qids in panel for qid in qids]
        assert len(set(r["id"] for r in rows))==len(rows)
        path=work/f"span-material-{split}.json"
        write_json(path,{"meetings":members,"queries":rows})
        multi=[r for r in rows if r["spans"]>1]
        release[split]={"sha256":digest(path),"meetings":len(members),"queries":len(rows),
            "multi_queries":len(multi),"multi_meetings":len({r["doc"] for r in multi}),
            "ids":[[r["id"],r["doc"],r["spans"],len(members[r["doc"]]["chunks"])] for r in rows]}
    assert release["fit"]["multi_queries"]>=47 and release["development"]["multi_queries"]>=16
    assert sum(release[split]["multi_queries"] for split in SPLITS[2:])>=45
    write_json(work/"span-case-lock.json",{"protocol":PROTOCOL,"sources":SOURCES,"source_meetings":SOURCE_COUNTS,
        "tokenizer_sha256":digest(token_lock),"partitions":release,"exclusions":exclusions,
        "source_meeting_partitions_sha256":keyed(sorted(hashes.items())),"required_chunks":INCLUDE,"chunk_tokens":CHUNK})


def scale(scores):
    return (scores-scores.min(axis=-1,keepdims=True))/np.maximum(np.ptp(scores,axis=-1,keepdims=True),1e-8)


def freeze_features(work,root,embed_assets,binding):
    import torch
    from eval_kam_scifact_verification import DEVICE,lock_encoder
    from prepare_kam_long_sparse import load_locked_tokenizer
    from run_kam_natural_feasibility import Encoder

    assert torch.cuda.get_device_name()==DEVICE
    codec,token_lock=load_locked_tokenizer(root)
    path=work/"span-case-lock.json"
    spec=read(path)
    assert spec["protocol"]==PROTOCOL and spec["tokenizer_sha256"]==digest(token_lock)
    encoder_path,encoder_pin=lock_encoder(embed_assets,binding)
    encoder=Encoder(encoder_path,batch=64)
    output={}
    for name,stamp in spec["partitions"].items():
        material=work/f"span-material-{name}.json"
        assert digest(material)==stamp["sha256"]
        data=read(material)
        tuples={}
        decode={}
        offsets={}
        joined=[]
        carried=[]
        for doc,row in data["meetings"].items():
            texts=[codec.decode(chunk,skip_special_tokens=False,clean_up_tokenization_spaces=False) for chunk in row["chunks"]]
            decode[doc]=texts
            tuples[doc]=[set(words(c)) for c in texts]
            offsets[doc]=slice(len(joined),len(joined)+len(texts))
            joined.extend(texts)
        encode_queries=[list(split_aspects(r["query"])) for r in data["queries"]]
        assert all(q[0]==r["query"] for q,r in zip(encode_queries,data["queries"],strict=True))
        start=perf_counter()
        chunks=encoder(joined,"passage",max_length=512).float().cpu().numpy()
        encoded=encoder([a for q in encode_queries for a in q],"query",max_length=192).float().cpu().numpy()
        encoder_seconds=perf_counter()-start
        at=0
        offset=0
        feature_matrix=[]
        for query,facets in zip(data["queries"],encode_queries,strict=True):
            q=encoded[at:at+len(facets)]
            at+=len(facets)
            d=query["doc"]
            pool=chunks[offsets[d]]
            scores=q@pool.T
            relative=scale(scores)
            doc_texts=decode[d]
            lexical=rank(query["query"],doc_texts,limit=len(pool))
            assert sorted(lexical)==list(range(len(pool)))
            lex_order=np.empty(len(pool))
            lex_order[lexical]=np.linspace(1.,0.,len(pool))
            q_words=set(words(query["query"]))
            overlap=np.asarray([len(ts&q_words)/max(1,len(q_words)) for ts in tuples[d]])
            position=np.linspace(0.,1.,len(pool))
            linear=np.column_stack((relative[0],relative.mean(axis=0),relative.max(axis=0),relative.min(axis=0),
                                    lex_order,overlap,position,np.minimum(position,1-position),pool*q[0]))
            fraction=np.asarray(query["witness_counts"])/np.asarray(query["witness_totals"])[:,None]
            assert linear.shape==(len(pool),len(FEATURE_NAMES)+pool.shape[1]) and fraction.shape==(query["spans"],len(pool))
            rank_e5=np.argsort(-scores[0],kind="stable")[:INCLUDE].tolist()
            rank_aspects=np.argsort(-relative.mean(axis=0),kind="stable")[:INCLUDE].tolist()
            oracle=np.argsort(-fraction.mean(axis=0),kind="stable")[:INCLUDE].tolist()
            carried.append({"id":query["id"],"doc":d,"start":offset,"width":len(pool),
                "ratios":fraction.tolist(),"baseline":{"lexical":lexical[:INCLUDE],"frozen-e5":rank_e5,
                "e5-aspects":rank_aspects,"oracle":oracle},"original_tokens":data["meetings"][d]["tokens"]})
            feature_matrix.append(np.asarray(linear,dtype=np.float32))
            offset+=len(pool)
        assert at==len(encoded) and len(carried)==stamp["queries"]
        scores_path=work/f"span-features-{name}.npy"
        metadata=work/f"span-index-{name}.json"
        merged=np.concatenate(feature_matrix)
        assert np.isfinite(merged).all()
        np.save(scores_path,merged,allow_pickle=False)
        write_json(metadata,carried)
        output[name]={"feature_sha256":digest(scores_path),"index_sha256":digest(metadata),
            "feature_shape":list(merged.shape),"encoder_seconds":encoder_seconds,"offline_chunks":len(joined),
            "query_aspects":len(encoded)}
    write_json(work/"span-feature-lock.json",{"protocol":PROTOCOL,"case_sha256":digest(path),
        "source_sha256":digest(SOURCE),"scalars":FEATURE_NAMES,"embedding_pin":encoder_pin,"gpu":DEVICE,"splits":output})


def load_index(work,split,cases,features):
    actual=features["splits"][split]
    file=work/f"span-features-{split}.npy"
    index=work/f"span-index-{split}.json"
    assert actual["feature_sha256"]==digest(file) and actual["index_sha256"]==digest(index)
    matrix=np.load(file,allow_pickle=False).astype(np.float64)
    assert list(matrix.shape)==actual["feature_shape"] and np.isfinite(matrix).all()
    rows=read(index)
    stamp=cases["partitions"][split]["ids"]
    assert [[r["id"],r["doc"],len(r["ratios"]),r["width"]] for r in rows]==stamp
    assert sum(row["width"] for row in rows)==len(matrix)
    return matrix, rows


def slices(rows):
    return [slice(r["start"],r["start"]+r["width"]) for r in rows]


def per_question_loss(scores, log_fractions):
    from scipy.special import logsumexp

    normalizer=logsumexp(scores)
    prob=np.exp(scores-normalizer)
    shared=logsumexp(log_fractions+scores,axis=1)
    posterior=np.exp(log_fractions+scores-shared[:,None])
    return normalizer-float(shared.mean()),prob-posterior.mean(axis=0)


def fixture():
    measured=[]
    logits=np.array([.6,-.7,.1],dtype=float)
    examples=np.array([[1.,.01,0.],[0.,.4,.3]])
    logs=lambda a: np.log(a,where=a>0,out=np.full_like(a,-np.inf))
    for labels in (examples.mean(axis=0,keepdims=True),examples):
        y=logs(labels)
        loss,gradient=per_question_loss(logits,y)
        direction=np.array([.17,-.73,.32])
        fraction=1e-6
        left,_=per_question_loss(logits-direction*fraction,y)
        right,_=per_question_loss(logits+direction*fraction,y)
        difference=abs((right-left)/(2*fraction)-float(gradient@direction))
        assert abs(gradient.sum())<1e-10 and difference<1e-8
        measured.append({"loss":loss,"directional_derivative_error":difference})
    assert measured[1]["loss"]>measured[0]["loss"]
    return measured


def weighting(rows):
    flags=[len(row["ratios"])>1 for row in rows]
    class_documents={flag:{r["doc"] for r,chosen in zip(rows,flags,strict=True) if flag==chosen}
                     for flag in (False,True)}
    n=Counter((flag,r["doc"]) for flag,r in zip(flags,rows,strict=True))
    result=np.asarray([.5/(len(class_documents[flag])*n[flag,r["doc"]]) for flag,r in zip(flags,rows,strict=True)])
    assert np.isclose(result.sum(),1.) and np.isclose(result[flags].sum(),.5)
    return result


def learn(matrix,rows,query_weights,arm,penalty):
    from scipy.optimize import minimize

    fractions=[np.asarray(r["ratios"]) for r in rows]
    if arm=="pooled":
        fractions=[a.mean(axis=0,keepdims=True) for a in fractions]
    masked=[np.log(x,where=x>0,out=np.full_like(x,-np.inf)) for x in fractions]
    partition=slices(rows)
    grad_score=np.empty(len(matrix))

    def loss(weight):
        linear=matrix@weight
        value=0.
        for group, span, a in zip(partition,masked,query_weights,strict=True):
            objective, local=per_question_loss(linear[group],span)
            value+=a*objective
            grad_score[group]=a*local
        return value+.5*penalty*(weight@weight),matrix.T@grad_score+penalty*weight

    fit=minimize(loss,np.zeros(matrix.shape[1]),jac=True,method="L-BFGS-B",
                 options={"maxiter":300,"gtol":1e-6,"ftol":1e-12})
    assert fit.success and np.isfinite(fit.x).all() and np.isfinite(fit.fun), fit.message
    return fit.x,{"loss":float(fit.fun),"updates":int(fit.nit),"evaluations":int(fit.nfev),
                  "norm":float(np.linalg.norm(fit.x)),"max_gradient":float(np.max(np.abs(fit.jac)))}


def choices(matrix,rows,weight):
    scores=matrix@weight
    return [np.argsort(-scores[s],kind="stable")[:INCLUDE].tolist() for s in slices(rows)]


def coverage(rows,selected):
    result=[]
    for row,indices in zip(rows,selected,strict=True):
        assert len(set(indices))==INCLUDE and min(indices)>=0 and max(indices)<row["width"]
        span=np.asarray(row["ratios"])[:,indices].sum(axis=-1)
        assert np.all((span>=0)&(span<=1+1e-8))
        result.append(span)
    return result


def locked(work):
    case_path=work/"span-case-lock.json"
    feature_path=work/"span-feature-lock.json"
    a,b=read(case_path),read(feature_path)
    assert a["protocol"]==b["protocol"]==PROTOCOL and b["source_sha256"]==digest(SOURCE)
    assert b["case_sha256"]==digest(case_path) and tuple(b["scalars"])==FEATURE_NAMES
    return a,b,{p.stem:digest(p) for p in (case_path,feature_path)}


def fit_select(work):
    a,b,raw=locked(work)
    audit=fixture()
    fit, train=load_index(work,"fit",a,b)
    val, dev=load_index(work,"development",a,b)
    center=fit.mean(axis=0)
    widths=np.maximum(fit.std(axis=0),1e-5)
    fit=(fit-center)/widths
    val=(val-center)/widths
    query_weights=weighting(train)
    mask=np.asarray([len(c["ratios"])>1 for c in dev])
    models={}
    for arm in FITTED:
        options={}
        for penalty in PENALTIES:
            w,info=learn(fit,train,query_weights,arm,penalty)
            response=coverage(dev,choices(val,dev,w))
            mins=np.array([min(r) for r in response])[mask]
            means=np.array([r.mean() for r in response])[mask]
            options[str(penalty)]={"min_span":float(mins.mean()),"mean_span":float(means.mean()),
                                   "weights":w.tolist(),"optimizer":info}
        pick=max(PENALTIES,key=lambda p:(options[str(p)]["min_span"],options[str(p)]["mean_span"],p))
        models[arm]={"selected_penalty":pick,"candidates":options,"chosen_weights":options[str(pick)]["weights"]}
    write_json(work/"span-selection.json",{"protocol":PROTOCOL,"source_sha256":digest(SOURCE),"parents":raw,
        "fitted":models,"center":center.tolist(),"scale":widths.tolist(),"training_fixture":audit,
        "validation_queries":int(mask.sum())})


def heldout(work,output):
    from eval_kam_longbench_multifield import document_ci

    a,b,raw=locked(work)
    seal=work/"span-selection.json"
    select=read(seal)
    assert select["protocol"]==PROTOCOL and select["parents"]==raw and select["source_sha256"]==digest(SOURCE)
    raw[seal.stem]=digest(seal)
    cohort=[]
    out={}
    for split in SPLITS[2:]:
        matrix, rows=load_index(work,split,a,b)
        matrix=(matrix-np.asarray(select["center"]))/np.asarray(select["scale"])
        selected={base:[r["baseline"][base] for r in rows] for base in BASELINES}
        started=perf_counter()
        for arm in FITTED:
            w=np.asarray(select["fitted"][arm]["chosen_weights"])
            selected[arm]=choices(matrix,rows,w)
        select_seconds=perf_counter()-started
        views={arm:coverage(rows,choice) for arm,choice in selected.items()}
        records=[]
        for i,row in enumerate(rows):
            records.append({"id":row["id"],"doc":row["doc"],"original_tokens":row["original_tokens"],
                "selection":{mode:sorted(choice[i]) for mode,choice in selected.items()},
                "span_coverage":{mode:values[i].tolist() for mode,values in views.items()}})
        out[split]={"records":records,"linear_scoring_seconds":select_seconds}
        cohort.extend(records)
    novel=work/"span-test-outcomes.json"
    write_json(novel,{"protocol":PROTOCOL,"selection_sha256":digest(seal),"sources":out})
    raw[novel.stem]=digest(novel)
    reports={}
    for name,rows in (("all",cohort),("overlength",[r for r in cohort if r["original_tokens"]>=7800]),
                      *((split,out[split]["records"]) for split in SPLITS[2:])):
        docs=np.asarray([r["doc"] for r in rows])
        minimum={}
        details={}
        for arm in (*BASELINES,*FITTED):
            v=[r["span_coverage"][arm] for r in rows]
            floor=np.asarray([min(x) for x in v])[None,:]
            minimum[arm]=floor
            details[arm]={"minimum_span":document_ci(floor,docs),"mean_span":document_ci(np.array([np.mean(x) for x in v])[None,:],docs),
                          "every_span_any_token":float((floor>0).mean()),"every_span_complete":float((floor>=1-1e-8).mean())}
        paired={ref:document_ci(minimum["balanced"]-minimum[ref],docs) for ref in ("pooled","lexical","e5-aspects","frozen-e5")}
        reports[name]={"queries":len(rows),"meetings":len(set(docs)),"models":details,"paired":paired}
    primary=reports["all"]["paired"]["pooled"]
    primary_gate=primary["mean"]>=.05 and primary["ci95_document"][0]>0
    write_json(output,{"protocol":PROTOCOL,"raw_sha256":raw,"reports":reports,"primary_gate":primary_gate,
        "advance_to_reader":primary_gate and all(x["mean"]>=0 for name,x in reports["all"]["paired"].items()),
        "selected_penalties":{name:r["selected_penalty"] for name,r in select["fitted"].items()}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    cli=p.add_subparsers(dest="phase",required=True)
    for phase,fields in (("prepare",("work","root")),("features",("work","root","encoder","binding")),
                         ("fit",("work",)),("test",("work","output"))):
        cmd=cli.add_parser(phase)
        for field in fields:
            cmd.add_argument(field,type=Path)
    a=p.parse_args()
    if a.phase=="prepare":
        prepare_cases(a.work,a.root)
    elif a.phase=="features":
        freeze_features(a.work,a.root,a.encoder,a.binding)
    elif a.phase=="fit":
        fit_select(a.work)
    else:
        heldout(a.work,a.output)

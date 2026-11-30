#!/usr/bin/env python3
"""Compare matched residual readers on SciFact with corpus retrieval held fixed."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import log, log1p
from pathlib import Path
from tarfile import open as tar_open
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, stable, words
from kam_adapter_preservation import LOW_RATE_KL_RECIPE, SEEDS, key
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import keyed, read

PROTOCOL = "kam-scifact-abstract-stance-v1"
SOURCE = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
DEVICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
LABELS = ("SUPPORT", "CONTRADICT", "NEI")
OPTIONS = ("The abstract directly supports the claim.",
           "The abstract directly contradicts the claim.",
           "The abstract provides insufficient evidence.")
ORDERS = ((0,1,2),(1,2,0),(2,0,1))
RETRIEVERS = ("bm25","dense","rrf")
GROUPS = ("bm25","dense","rrf","judged")
READER_DEPTH = 4
RANK_DEPTH = 10
BATCH = 24
SHARDS = 3
RUNS = ((0,"untouched","pretrained"),*((seed,LOW_RATE_KL_RECIPE,arm) for seed in SEEDS for arm in ("kam","dot")))


def source_data(path):
    assert digest(path)==SOURCE

    def rows(name):
        file=tar.extractfile(f"data/{name}.jsonl")
        assert file is not None
        body=file.read()
        return [json.loads(row) for row in body.splitlines()],sha256(body).hexdigest()

    with tar_open(path,"r:gz") as tar:
        corpus,corpus_hash=rows("corpus")
        dev,dev_hash=rows("claims_dev")
        train,train_hash=rows("claims_train")
    assert (len(corpus),len(dev),len(train))==(5183,300,809)
    assert not ({row["id"] for row in dev}&{row["id"] for row in train})
    documents={row["doc_id"]:row for row in corpus}
    assert len(documents)==5183 and all(doc["abstract"] for doc in documents.values())
    labeled=[]
    for item in sorted(dev,key=lambda row:row["id"]):
        annotations={}
        for doc,reasons in item["evidence"].items():
            idx=int(doc)
            assert idx in documents
            assert all(1<=len(r["sentences"])<=3 for r in reasons)
            assert all(0<=s<len(documents[idx]["abstract"]) for r in reasons for s in r["sentences"])
            evidence_labels={r["label"] for r in reasons}
            assert len(evidence_labels)==1
            annotations[idx]=evidence_labels.pop()
        possible=set(annotations.values())
        assert len(possible)<=1 and possible.issubset(LABELS[:2])
        label=next(iter(possible),"NEI")
        assert set(item["cited_doc_ids"]).issubset(documents)
        labeled.append({"id":item["id"],"claim":item["claim"],"truth":label,
                        "annotated":annotations,"cited":item["cited_doc_ids"]})
    assert Counter(r["truth"] for r in labeled)=={"SUPPORT":124,"CONTRADICT":64,"NEI":112}
    return documents,labeled,{"corpus":corpus_hash,"claims_dev":dev_hash,"claims_train":train_hash}


class CorpusBM25:
    def __init__(self, passages):
        normal=[]
        index=defaultdict(list)
        for row, text in enumerate(passages):
            counts=Counter(words(text))
            normal.append(sum(counts.values()))
            for token, value in counts.items():
                index[token].append((row,value))
        length=np.asarray(normal,dtype=np.float64)
        scale=1.2*(.25+.75*length/length.mean())
        size=len(length)
        self.postings={}
        self.size=size
        for term, data in index.items():
            ids,cnt=np.asarray(data,dtype=np.int64).T
            idf=log1p((size-len(ids)+.5)/(len(ids)+.5))
            self.postings[term]=(ids,idf*cnt*2.2/(cnt+scale[ids]))

    def scores(self, query):
        output=np.zeros(self.size,dtype=np.float64)
        for term in sorted(set(words(query))):
            if term in self.postings:
                ids,scores=self.postings[term]
                output[ids]+=scores
        return output


def lock_encoder(assets, binding):
    model=assets/"encoder"
    pin=read(binding/"frozen"/"binding-manifest.json")["encoder"]
    actual=read(assets/"revisions.json")["intfloat/e5-small-v2"]
    assert actual==pin["revision"]
    assert all(digest(model/f)==h for f,h in pin["files"].items())
    return model,pin


def retrieval(work, root, assets, binding):
    import torch
    from prepare_kam_long_sparse import load_locked_tokenizer
    from run_kam_natural_feasibility import Encoder

    assert torch.cuda.get_device_name()==DEVICE
    path=work/"data.tar.gz"
    documents, claims, splits=source_data(path)
    doc_ids=sorted(documents)
    passages=[documents[i]["title"]+". "+" ".join(documents[i]["abstract"]) for i in doc_ids]
    model,pin=lock_encoder(assets,binding)
    started=perf_counter()
    lexical=CorpusBM25(passages)
    lexical_index=perf_counter()-started
    encoder=Encoder(model,batch=64)
    started=perf_counter()
    vectors=encoder(passages,"passage",max_length=512)
    torch.cuda.synchronize()
    dense_index=perf_counter()-started
    assert vectors.shape==(len(passages),384) and torch.isfinite(vectors).all()
    codec,token_path=load_locked_tokenizer(root)
    hashes={}
    for seed,recipe,arm in RUNS:
        if arm!="pretrained":
            name=key(seed,recipe,arm)
            receipt=root/f"train-{name}.json"
            lock=read(receipt)
            assert lock["seed"]==seed and lock["arm"]==arm and lock["kl_weight"]==.5
            hashes[name]={"adapter_sha256":lock["adapter_sha256"],"training_receipt_sha256":digest(receipt)}
    reports,prompts=[],[]
    for i,row in enumerate(claims):
        query=row["claim"]
        times={}
        start=perf_counter()
        bm25=lexical.scores(query)
        a=np.argsort(-bm25,kind="stable")
        times["bm25"]=perf_counter()-start
        start=perf_counter()
        q=encoder([query],"query",max_length=512)[0]
        dense=(vectors@q).float().cpu().numpy()
        b=np.argsort(-dense,kind="stable")
        times["dense"]=perf_counter()-start
        start=perf_counter()
        position_a=np.empty(len(a),dtype=np.int32)
        position_b=np.empty(len(b),dtype=np.int32)
        positions=np.arange(1,len(a)+1)
        position_a[a]=positions
        position_b[b]=positions
        c=np.argsort(-(1/(60+position_a)+1/(60+position_b)),kind="stable")
        times["rrf"]=perf_counter()-start+times["bm25"]+times["dense"]
        rank={m:[doc_ids[pos] for pos in seq[:RANK_DEPTH]] for m,seq in zip(RETRIEVERS,(a,b,c),strict=True)}
        judged=sorted(row["annotated"] if row["annotated"] else row["cited"])
        pool=sorted(set(judged).union(*(r[:READER_DEPTH] for r in rank.values())))
        assert len(pool)>=READER_DEPTH
        sizes=[]
        for doc in pool:
            paper=documents[doc]
            text=f"Title: {paper['title']}\nAbstract:\n" + "\n".join(paper["abstract"])
            items=[]
            for order in ORDERS:
                options="\n".join(f"{label}. {OPTIONS[j]}" for label,j in zip("ABC",order,strict=True))
                message=("Assess the scientific claim against the supplied abstract. Use only that abstract. "
                         "An abstract about a different population or outcome may provide insufficient evidence. "
                         f"Reply with just A, B, or C.\n\nClaim: {query}\n\n{text}\n\n{options}\n\nChoice:")
                rendered=codec.apply_chat_template([{"role":"user","content":message}],tokenize=False,
                                                  add_generation_prompt=True)
                tokens=codec.encode(rendered,add_special_tokens=False,verbose=False)
                assert len(tokens)<4096
                items.append(tokens)
            prompts.append({"id":row["id"],"doc":doc,"ids":items})
            sizes.append(max(map(len,items)))
        reports.append({"id":row["id"],"truth":row["truth"],"claim_sha256":stable(query),
            "annotated":row["annotated"],"cited":row["cited"],"candidate_ids":pool,"max_prompt_lengths":sizes,
            "ranking":rank,"retrieval_seconds":None if i==0 else times})
    inputs=work/"stance-inputs.json"
    write_json(inputs,prompts)
    write_json(work/"scifact-manifest.json",{"protocol":PROTOCOL,"publisher_sha256":SOURCE,
        "model_tokenizer_sha256":digest(token_path),"publisher_member_sha256":splits,
        "corpus":len(doc_ids),"corpus_order_sha256":keyed(doc_ids),"encoder":pin,
        "retrieval_index_build_seconds":{"bm25":lexical_index,"dense":dense_index},"retrieval_depth":RANK_DEPTH,
        "reader_depth":READER_DEPTH,"task":"labeled publisher dev","token_inputs_sha256":digest(inputs),
        "reader_runs":RUNS,"adapter_pins":hashes,"label_order":LABELS,"order_permutations":ORDERS,"claims":reports})


def reader(work, root, index, shard):
    import torch
    from eval_kam_adapter_preservation import load_checkpoint
    from eval_kam_pretrained import next_logits,pad

    assert torch.cuda.get_device_name()==DEVICE
    manifest,inputs=work/"scifact-manifest.json",work/"stance-inputs.json"
    spec=read(manifest)
    assert spec["protocol"]==PROTOCOL and spec["token_inputs_sha256"]==digest(inputs)
    assert spec["model_tokenizer_sha256"]==digest(root/"model"/"tokenizer.json")
    assert [list(run) for run in RUNS]==spec["reader_runs"]
    seed, recipe, arm=RUNS[index]
    assert 0<=shard<SHARDS and len(spec["claims"])==300
    exact=spec["claims"][100*shard:100*(shard+1)]
    ids={r["id"] for r in exact}
    selected=[r for r in read(inputs) if r["id"] in ids]
    assert [(r["id"],r["doc"]) for r in selected]==[(r["id"],doc) for r in exact for doc in r["candidate_ids"]]
    model,codec,stack,loaded=load_checkpoint(root,seed,recipe,arm)
    if arm!="pretrained":
        pinned=spec["adapter_pins"][key(seed,recipe,arm)]
        assert pinned["adapter_sha256"]==loaded["adapter_sha256"]
    letters=[codec.encode(x,add_special_tokens=False) for x in "ABC"]
    assert len(set(t[0] for t in letters))==3 and all(len(t)==1 for t in letters)
    projection=model.lm_head.weight.index_select(0,torch.tensor([x[0] for x in letters],device="cuda"))
    deck=[(i,turn,prompt) for i, row in enumerate(selected) for turn,prompt in enumerate(row["ids"])]
    order=sorted(deck,key=lambda item:(len(item[2]),item[0],item[1]))
    scores=np.empty((len(selected),3,3),dtype=np.float64)
    timing=[]
    for at in range(0,len(order),BATCH):
        group=order[at:at+BATCH]
        data,mask=pad([row[-1] for row in group],codec.pad_token_id)
        if at==0:
            next_logits(model,stack,data,mask,projection=projection)
        torch.cuda.synchronize()
        start=perf_counter()
        number,_=next_logits(model,stack,data,mask,projection=projection)
        out=number.tolist()
        timing.append({"n":len(group),"seconds":perf_counter()-start,"width":data.shape[1]})
        for (i,turn,_), logits in zip(group,out,strict=True):
            scores[i,turn,list(ORDERS[turn])]=logits
    assert np.isfinite(scores).all()
    file=work/f"scifact-reader-{index}-{shard}.json"
    write_json(file,{"protocol":PROTOCOL,"index":index,"shard":shard,"seed":seed,"recipe":recipe,"arm":arm,
        "adapter_sha256":loaded["adapter_sha256"],"manifest_sha256":digest(manifest), "gpu":DEVICE,
        "torch":str(torch.__version__),"source_sha256":digest(Path(__file__)), "timing":timing,
        "records":[{"id":row["id"],"doc":row["doc"],"canonical_logits":values.tolist()}
                   for row,values in zip(selected,scores,strict=True)]})


def estimate_claim(recs, docs, truth, annotated, pooled):
    outputs=[]
    for doc in docs:
        value=np.asarray(recs[doc])
        v=value.mean(axis=0) if pooled else value[0]
        label=int(np.argmax(v[:2]))
        if v[0]==v[1] and v[0]>v[2]:
            continue
        if v[label]>v[2]:
            outputs.append((float(v[label]-v[2]),doc,LABELS[label]))
    chosen=max(outputs,default=(0,None,"NEI"),key=lambda item:(item[0],-item[1]))
    predicted=chosen[2]
    correct=truth==predicted
    joint=correct and (truth=="NEI" or annotated.get(chosen[1])==predicted)
    tp=sum(annotated.get(doc)==label for _,doc,label in outputs)
    return {"label":predicted,"correct":correct,"joint":joint,"abstract_tp":tp,"abstract_predicted":len(outputs),
            "abstract_gold":len(annotated)}


def summary(work):
    manifest=work/"scifact-manifest.json"
    spec=read(manifest)
    assert spec["protocol"]==PROTOCOL and spec["corpus"]==5183
    claims=spec["claims"]
    labels=[r["truth"] for r in claims]
    positive=np.asarray([s!="NEI" for s in labels])
    by_id={r["id"]:r for r in claims}
    data,raw,sources={}, {manifest.stem:digest(manifest)},set()
    for index,(seed,recipe,arm) in enumerate(RUNS):
        one=defaultdict(dict)
        for shard in range(SHARDS):
            path=work/f"scifact-reader-{index}-{shard}.json"
            packet=read(path)
            assert (packet["index"],packet["shard"],packet["seed"],packet["recipe"],packet["arm"])==(index,shard,seed,recipe,arm)
            assert packet["manifest_sha256"]==digest(manifest) and packet["gpu"]==DEVICE
            sources.add((packet["source_sha256"],packet["torch"]))
            want=spec["adapter_pins"].get(key(seed,recipe,arm),{}).get("adapter_sha256")
            assert packet["adapter_sha256"]==want
            exact=claims[100*shard:100*(shard+1)]
            assert [(r["id"],r["doc"]) for r in packet["records"]]==[(r["id"],j) for r in exact for j in r["candidate_ids"]]
            for row in packet["records"]:
                one[row["id"]][row["doc"]]=row["canonical_logits"]
            raw[path.stem]=digest(path)
        data[seed,arm]=one
    assert len(sources)==1 and len(by_id)==300
    retrieval={}
    for method in RETRIEVERS:
        hits={n:[] for n in (1,4,8,10)}
        ndcg=[]
        for claim in claims:
            gold=set(map(int,claim["annotated"]))
            if not gold:
                continue
            docs=claim["ranking"][method]
            assert len(docs)==len(set(docs))==RANK_DEPTH
            for n in hits:
                hits[n].append(len(set(docs[:n])&gold)/len(gold))
            dcg=sum(1/log(i+2,2) for i,doc in enumerate(docs) if doc in gold)
            ceiling=sum(1/log(i+2,2) for i in range(min(len(gold),RANK_DEPTH)))
            ndcg.append(dcg/ceiling)
        clocks=[c["retrieval_seconds"][method] for c in claims if c["retrieval_seconds"] is not None]
        retrieval[method]={"positive_claims":len(ndcg),"recall":{k:float(np.mean(v)) for k,v in hits.items()},
            "ndcg10":float(np.mean(ndcg)),"serial_p50_p95_ms":(1000*np.quantile(clocks,(.5,.95))).tolist()}
    details,paired={},{}
    for group in GROUPS:
        details[group]={}
        for pool in (False,True):
            result={}
            reports={}
            for arm in ("pretrained","dot","kam"):
                seeds=(0,) if arm=="pretrained" else SEEDS
                values=[]
                for seed in seeds:
                    outcomes=[]
                    for claim in claims:
                        annotated={int(k):v for k,v in claim["annotated"].items()}
                        if group=="judged":
                            docs=sorted(annotated or claim["cited"])
                        else:
                            docs=claim["ranking"][group][:READER_DEPTH]
                        outcomes.append(estimate_claim(data[seed,arm][claim["id"]],docs,claim["truth"],annotated,pool))
                    values.append(outcomes)
                report={}
                for name in ("correct","joint"):
                    flags=np.asarray([[r[name] for r in s] for s in values])
                    report[name]=float(flags.mean())
                    if name=="joint":
                        report["joint_evidence_claims"]=float(flags[:,positive].mean())
                        result[arm]=flags[:,positive].astype(float)
                prediction=np.array([[r["label"] for r in s] for s in values])
                gold=np.asarray(labels)[None,:]
                f1={}
                for label in LABELS:
                    chosen=prediction==label
                    correct=(gold==label)&chosen
                    f1[label]=float((2*correct.sum(axis=1)/(chosen.sum(axis=1)+(gold==label).sum())).mean())
                report["macro_f1"]=sum(f1.values())/len(LABELS)
                report["class_f1"]=f1
                report["abstention_on_annotated_nei"]=float((prediction[:,~positive]=="NEI").mean())
                tuples=[(sum(r["abstract_tp"] for r in v),sum(r["abstract_predicted"] for r in v),
                         sum(r["abstract_gold"] for r in v)) for v in values]
                report["abstract_stance_only_f1"]=float(np.mean([2*tp/(p+g) for tp,p,g in tuples]))
                reports[arm]=report
            name="pooled" if pool else "single"
            details[group][name]=reports
            if pool:
                delta=result["kam"]-result["dot"]
                draws=np.random.default_rng(734241).integers(delta.shape[1],size=(10000,delta.shape[1]))
                paired[group]={"change":float(delta.mean()),"ci95_claim":np.quantile(
                            delta.mean(axis=0)[draws].mean(axis=1),(.025,.975)).tolist(),"by_seed":delta.mean(axis=1).tolist()}
    primary=paired["rrf"]
    by_arm=details["rrf"]["pooled"]
    abstain=by_arm["kam"]["abstention_on_annotated_nei"]-by_arm["dot"]["abstention_on_annotated_nei"]
    return {"protocol":PROTOCOL,"claims":len(claims),"raw_sha256":raw,"retrieval":retrieval,"matched_readers":details,
        "paired_joint_evidence":paired,"primary_gate":{"joint":primary["change"]>=.03 and primary["ci95_claim"][0]>0,
        "annotated_nei":abstain>=-.02,"abstention_difference":abstain}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="stage",required=True)
    for mode,args in (("retrieval",("work","root","assets","binding")),("reader",("work","root")),
                      ("summary",("work","output"))):
        cmd=sub.add_parser(mode)
        for arg in args:
            cmd.add_argument(arg,type=Path)
        if mode=="reader":
            cmd.add_argument("--index",choices=range(len(RUNS)),type=int,required=True)
            cmd.add_argument("--shard",choices=range(SHARDS),type=int,required=True)
    a=parser.parse_args()
    if a.stage=="retrieval":
        retrieval(a.work,a.root,a.assets,a.binding)
    elif a.stage=="reader":
        reader(a.work,a.root,a.index,a.shard)
    else:
        write_json(a.output,summary(a.work))

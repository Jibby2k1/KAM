#!/usr/bin/env python3
"""Learn a duplicate-evidence penalty from independent summary-sentence witnesses."""

import argparse
from bisect import bisect_right
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
from tarfile import open as open_tar
from time import perf_counter

import numpy as np

from audit_kam_natural_data import digest, rank, stable
from eval_kam_qmsum_evidence_budget import CHUNK, INCLUDE
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import read


PROTOCOL = "kam-explain-meetsum-diverse-selection-v1"
COMMIT = "d8459311a6578cd438a785bf19dd2fa757ade1c5"
SOURCE_SHA = "fae043cc3a2da1418bd6f2cc9ca4c63ee5e375f5fa6e9b919477e005281108d7"
SPLITS = {"train":161,"val":35,"test":35}
DEPTHS = (16,32,64)
PENALTIES = (0.,.025,.05,.1,.2,.4,.6,1.)
METHODS = ("cosine","ordered-distance","learned")


def transcript(meeting):
    result, ranges, offset = [], [], 0
    for ti, turn in enumerate(meeting["meeting_transcripts"]):
        start = f"{turn['speaker']}: "
        offset += len(start)
        result.append(start)
        for si, sentence in enumerate(turn["sentence_level_content"]):
            assert (ti,si)==(sentence["turn_index"],sentence["sent_index"])
            content = sentence["dialogue_sentence"]
            assert isinstance(content,str)
            if content:
                ranges.append((ti,si,offset,offset+len(content),content,turn["speaker"]))
            result.append(content+" ")
            offset += len(content)+1
        result.append("\n")
        offset += 1
    text = "".join(result)
    assert len(text)==offset
    return text, ranges


def encode_transcript(codec,text,anchors):
    encoded = codec(text,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
    ids = encoded["input_ids"]
    count = len(ids)//CHUNK
    ends = [b for _,_,_,b,_,_ in anchors]
    mass = np.zeros((len(anchors),count),dtype=np.int64)
    totals = np.zeros(len(anchors),dtype=np.int64)
    for i,(a,b) in enumerate(encoded["offset_mapping"]):
        assert 0<=a<b<=len(text)
        midpoint = (a+b-1)//2
        j = bisect_right(ends,midpoint)
        if j<len(anchors) and anchors[j][2]<=midpoint:
            totals[j] += 1
            if i//CHUNK<count:
                mass[j,i//CHUNK] += 1
    chunks = [ids[at:at+CHUNK] for at in range(0,count*CHUNK,CHUNK)]
    return chunks,mass,totals


def prepare(archive,work,root):
    from prepare_kam_long_sparse import load_locked_tokenizer

    assert digest(archive)==SOURCE_SHA
    codec, tokenizer = load_locked_tokenizer(root)
    sources = {part:[] for part in SPLITS}
    digests = set()
    keys = set()
    exclusions = Counter()
    with open_tar(archive,"r:gz") as packet:
        for member in packet:
            if not (member.isfile() and "/data/ExplainMeetSum/" in member.name and member.name.endswith(".json")):
                continue
            _,_,_,part,name = member.name.split("/")
            doc = name.removesuffix(".json")
            assert doc not in keys and part in SPLITS
            keys.add(doc)
            stream = packet.extractfile(member)
            source = json.load(stream)
            text,anchors = transcript(source)
            sha = stable(text)
            assert sha not in digests
            digests.add(sha)
            chunks,mass,totals = encode_transcript(codec,text,anchors)
            position = {(ti,si):j for j,(ti,si,_,_,_,_) in enumerate(anchors)}
            queries = []
            if len(chunks)>=12:
                for row in source["explainable_qmsum"]["specific_query_list"]:
                    groups = []
                    for sentence in row["explainable_answer"]:
                        central = set()
                        for label in sentence["evidence"]:
                            if label["type"]!="CES":
                                continue
                            j = position[label["turn_index"],label["sent_index"]]
                            assert " ".join(anchors[j][4].split())==" ".join(label["content"].split())
                            assert anchors[j][5]==label["speaker"]
                            if totals[j]>0 and mass[j].sum()>0:
                                central.add(j)
                        if central:
                            groups.append(central)
                    if len(groups)<2 or any(not (g-set.union(set(),*(other for j,other in enumerate(groups) if j!=i)))
                                             for i,g in enumerate(groups)):
                        exclusions[f"{part}-not-independent-groups"]+=1
                        continue
                    # Score each sentence group by its covered central-evidence token fraction.
                    scores = np.stack([mass[sorted(g)].sum(axis=0) for g in groups])
                    lengths = np.asarray([totals[sorted(g)].sum() for g in groups])
                    assert np.all(scores.sum(axis=1)<=lengths) and np.all(scores.sum(axis=1)>0)
                    queries.append({"id":stable(doc+row["query"]+row["answer"]),"query":row["query"],
                                    "counts":scores.tolist(),"totals":lengths.tolist()})
            else:
                exclusions[f"{part}-short"]+=1
            sources[part].append({"meeting":doc,"transcript_sha256":sha,"chunks":chunks if queries else [],"queries":queries})
    assert {p:len(x) for p,x in sources.items()}==SPLITS
    audit = {}
    for p,rows in sources.items():
        file = work/f"explain-cases-{p}.json"
        write_json(file,rows)
        ids = [row["id"] for group in rows for row in group["queries"]]
        assert len(ids)==len(set(ids)) and len(ids)>100
        audit[p] = {"sha256":digest(file),"n":len(ids),"meetings":sum(bool(r["queries"]) for r in rows),
                    "chunks":sum(len(r["chunks"]) for r in rows),"cases":[{"id":r["id"],"meeting":m["meeting"],
                     "text":m["transcript_sha256"],"groups":len(r["totals"])} for m in rows for r in m["queries"]]}
    write_json(work/"explain-case-lock.json",{"protocol":PROTOCOL,"source_sha256":digest(archive),
        "tokenizer_sha256":digest(tokenizer),"splits":audit,"exclusions":dict(exclusions),"chunk":CHUNK,"budget":INCLUDE,
        "evaluator_sha256":digest(Path(__file__))})


def features(work,root,assets,binding,part):
    import torch
    from eval_kam_scifact_verification import DEVICE,lock_encoder
    from prepare_kam_long_sparse import load_locked_tokenizer
    from run_kam_natural_feasibility import Encoder

    assert torch.cuda.get_device_name()==DEVICE
    lock = work/"explain-case-lock.json"
    info = read(lock)
    source = work/f"explain-cases-{part}.json"
    assert digest(source)==info["splits"][part]["sha256"] and digest(Path(__file__))==info["evaluator_sha256"]
    rows = [m for m in read(source) if m["queries"]]
    codec,tok = load_locked_tokenizer(root)
    assert digest(tok)==info["tokenizer_sha256"]
    path, stamp = lock_encoder(assets,binding)
    enc = Encoder(path,batch=64)
    texts = [codec.decode(c,skip_special_tokens=False,clean_up_tokenization_spaces=False) for m in rows for c in m["chunks"]]
    questions = [q["query"] for m in rows for q in m["queries"]]
    before = perf_counter()
    embedded = enc(texts,"passage",max_length=512).float().cpu().numpy()
    queries = enc(questions,"query",max_length=192).float().cpu().numpy()
    elapsed = perf_counter()-before
    left = right = 0
    outcomes = []
    matrices = {}
    for m in rows:
        n = len(m["chunks"])
        width = len(m["queries"])
        vectors = embedded[left:left+n]
        matrices[m["meeting"]] = (vectors@vectors.T).clip(-1,1).tolist()
        local = texts[left:left+n]
        for i,q in enumerate(m["queries"]):
            quality = vectors@queries[right+i]
            bm25 = rank(q["query"],local,limit=len(local))
            assert sorted(bm25)==list(range(len(local)))
            outcomes.append({key:q[key] for key in ("id","counts","totals")}|
                {"meeting":m["meeting"],"bm25":bm25,"quality":quality.tolist()})
        left += n
        right += width
    assert (left,right)==(len(texts),len(questions))
    write_json(work/f"explain-feature-{part}.json",{"protocol":PROTOCOL,"part":part,
        "case_sha256":digest(lock),"encoder_pin":stamp,"gpu":DEVICE,"encoding_seconds":elapsed,
        "records":outcomes,"chunk_matrices":matrices})


def normalized(x):
    return (x-x.min())/max(float(np.ptp(x)),1e-8)


def pair_features(row):
    quality = normalized(np.asarray(row["quality"]))
    width = len(quality)
    cosine = np.asarray(row["chunk_matrix"])
    assert cosine.shape==(width,width) and np.all(np.isfinite(cosine))
    indices = np.arange(width)
    distance = np.abs(indices[:,None]-indices)
    inverse = 1/(1+distance)
    lex = np.empty(width)
    lex[row["bm25"]] = np.linspace(1.,0.,width)
    low = np.minimum(quality[:,None],quality)
    high = np.maximum(quality[:,None],quality)
    features = np.stack((cosine,low,high,high-low,1-distance/(width-1),inverse,
                         np.minimum(lex[:,None],lex),np.maximum(lex[:,None],lex)),axis=-1)
    return quality,features


def supervised_pairs(row,features):
    counts = np.asarray(row["counts"])
    eligible = np.flatnonzero(counts.sum(axis=0)>0)
    facets = [set(np.flatnonzero(counts[:,k])) for k in range(counts.shape[1])]
    by_relation = {same:[] for same in (False,True)}
    for i,j in combinations(eligible,2):
        by_relation[bool(facets[i]&facets[j])].append((int(i),int(j)))
    if min(map(len,by_relation.values()))==0:
        return None
    rng = np.random.default_rng(int(row["id"][:16],16))
    sides = []
    for same,pairs in by_relation.items():
        chosen = np.asarray(pairs)[rng.choice(len(pairs),size=min(64,len(pairs)),replace=False)]
        sides.append((features[chosen[:,0],chosen[:,1]],int(same)))
    return sides


def read_features(work,part,expected):
    case = work/"explain-case-lock.json"
    path = work/f"explain-feature-{part}.json"
    x=read(path)
    assert x["protocol"]==PROTOCOL and x["part"]==part and x["case_sha256"]==digest(case)
    assert [(r["id"],r["meeting"]) for r in x["records"]]==[(r["id"],r["meeting"]) for r in expected["cases"]]
    assert {r["meeting"] for r in x["records"]} == set(x["chunk_matrices"])
    for row in x["records"]:
        row["chunk_matrix"] = x["chunk_matrices"][row["meeting"]]
    return x,digest(path)


def fit(rows):
    from scipy.optimize import minimize
    from scipy.special import expit

    blocks = [(r["meeting"],supervised_pairs(r,pair_features(r)[1])) for r in rows]
    by_doc = Counter(doc for doc,result in blocks if result is not None)
    blocks = [(doc,result) for doc,result in blocks if result is not None]
    assert len(blocks)>100
    inputs,labels,weights = [],[],[]
    for doc,result in blocks:
        for features,typ in result:
            inputs.append(features)
            labels.extend([float(typ)]*len(features))
            weights.extend([.5/(len(by_doc)*by_doc[doc]*len(features))]*len(features))
    matrix = np.concatenate(inputs)
    y = np.asarray(labels)
    w = np.asarray(weights)
    assert np.isclose(w.sum(),1.) and np.isclose(w@y,.5)
    center = w@matrix
    scale = np.maximum(np.sqrt(w@(matrix-center)**2),1e-6)
    data = np.c_[np.ones(len(matrix)),(matrix-center)/scale]

    def objective(beta):
        z = data@beta
        return float(w@(np.logaddexp(0,z)-z*y)+.05*(beta@beta)), data.T@(w*(expit(z)-y))+.1*beta

    solution = minimize(objective,np.zeros(data.shape[1]),jac=True,method="L-BFGS-B",
                        options={"ftol":1e-12,"gtol":1e-8,"maxiter":500})
    assert solution.success and np.isfinite(solution.fun)
    return {"center":center.tolist(),"scale":scale.tolist(),"weights":solution.x.tolist(),
            "queries":len(blocks),"meetings":len(by_doc),"pairs":len(matrix),"fitted_nll_regularized":float(solution.fun)}


def penalties(row, fitted):
    from scipy.special import expit

    score,data = pair_features(row)
    x = np.asarray(fitted["weights"])
    dup = expit(x[0]+((data-fitted["center"])/fitted["scale"])@x[1:])
    cosine = (data[...,0]+1)/2
    return score, {"cosine":cosine,"ordered-distance":data[...,4],"learned":dup}


def select(score,duplicate,top,penalty):
    pool = list(map(int,top))
    out = []
    while len(out)<INCLUDE:
        best = max(pool,key=lambda j:(float(score[j])-
                   penalty*max((duplicate[j,k] for k in out),default=0.),-j))
        out.append(best)
        pool.remove(best)
    return out


def coverage(row, ids):
    fractions = np.asarray(row["counts"])[:,ids].sum(axis=1)/np.asarray(row["totals"])
    assert np.all((fractions>=0)&(fractions<=1+1e-9))
    return fractions.tolist()


def choices(row,fit_state):
    base, methods = penalties(row,fit_state)
    ranked = np.argsort(-base,kind="stable")
    return ranked,base,methods


def choose(work):
    p = work/"explain-case-lock.json"
    spec = read(p)
    assert spec["protocol"]==PROTOCOL and spec["evaluator_sha256"]==digest(Path(__file__))
    train,sha_train = read_features(work,"train",spec["splits"]["train"])
    dev,sha_dev = read_features(work,"val",spec["splits"]["val"])
    assert train["encoder_pin"]==dev["encoder_pin"]
    fit_state = fit(train["records"])
    estimates = {m:{str(k):{str(l):[] for l in PENALTIES} for k in DEPTHS} for m in METHODS}
    designs = [(m,k,l) for m in METHODS for k in DEPTHS for l in PENALTIES]
    for r in dev["records"]:
        ranked,base,methods = choices(r,fit_state)
        for method,k,l in designs:
            value = min(coverage(r,select(base,methods[method],ranked[:k],l)))
            estimates[method][str(k)][str(l)].append(value)
    scores = {m:{k:{l:float(np.mean(xs)) for l,xs in results.items()} for k,results in sizes.items()}
              for m,sizes in estimates.items()}
    chosen = {m:{k:max(PENALTIES,key=lambda l:(rs[str(l)],-l)) for k,rs in ks.items()} for m,ks in scores.items()}
    write_json(work/"explain-selection.json",{"protocol":PROTOCOL,"source_sha256":digest(Path(__file__)),
        "case_sha256":digest(p),"train_features_sha256":sha_train,"validation_features_sha256":sha_dev,
        "encoder_pin":train["encoder_pin"],"fit":fit_state,"validation":scores,"penalties":chosen})


def test(work,output):
    from eval_kam_longbench_multifield import document_ci
    from scipy.stats import rankdata

    p = work/"explain-case-lock.json"
    spec = read(p)
    seal = work/"explain-selection.json"
    locked = read(seal)
    assert locked["protocol"]==PROTOCOL and locked["source_sha256"]==digest(Path(__file__)) and locked["case_sha256"]==digest(p)
    data,sha = read_features(work,"test",spec["splits"]["test"])
    assert data["encoder_pin"]==locked["encoder_pin"]
    outcomes = []
    for row in data["records"]:
        ranked,base,methods = choices(row,locked["fit"])
        parts = supervised_pairs(row,pair_features(row)[1])
        auc = {}
        if parts is not None:
            cosine = np.concatenate([x[:,0] for x,_ in parts])
            z = np.concatenate([((x-locked["fit"]["center"])/locked["fit"]["scale"])@locked["fit"]["weights"][1:]
                                for x,_ in parts])
            truth = np.concatenate([np.full(len(xs),kind,dtype=bool) for xs,kind in parts])
            for k,value in (("cosine",cosine),("learned",z)):
                pos,n = int(truth.sum()),len(truth)
                auc[k] = float((rankdata(value)[truth].sum()-pos*(pos+1)/2)/(pos*(n-pos)))
        cases = {"frozen-e5":ranked[:INCLUDE].tolist(),"lexical":row["bm25"][:INCLUDE]}
        budget = []
        for k in DEPTHS:
            budget.append(min(coverage(row,ranked[:k].tolist())))
            for m in METHODS:
                cases[f"{m}-{k}"] = select(base,methods[m],ranked[:k],locked["penalties"][m][str(k)])
        outcomes.append({"id":row["id"],"meeting":row["meeting"],"selection":cases,
            "coverage":{name:coverage(row,ids) for name,ids in cases.items()},"union_minimum":budget,"within_pair_auc":auc})
    path = work/"explain-test-outcomes.json"
    write_json(path,{"protocol":PROTOCOL,"selection_sha256":digest(seal),"feature_sha256":sha,
        "test_encoding_seconds":data["encoding_seconds"],"outcomes":outcomes})
    docs = np.asarray([r["meeting"] for r in outcomes])
    arrays = {m:np.asarray([min(r["coverage"][m]) for r in outcomes]) for m in outcomes[0]["coverage"]}
    scores = {m:{"minimum_coverage":document_ci(s[None,:],docs),"every_group_has_evidence":float((s>0).mean())}
              for m,s in arrays.items()}
    target = arrays["learned-32"]
    diffs = {m:document_ci((target-arrays[m])[None,:],docs) for m in ("frozen-e5","cosine-32","ordered-distance-32")}
    promotion = all(diffs[m]["mean"]>=theta and diffs[m]["ci95_document"][0]>0
                    for m,theta in (("frozen-e5",.05),("cosine-32",.03)))
    dup_evidence = {m:float(np.mean([r["within_pair_auc"][m] for r in outcomes if r["within_pair_auc"]])) for m in ("cosine","learned")}
    write_json(output,{"protocol":PROTOCOL,"pairs_of_matched_witnesses":sum(bool(r["within_pair_auc"]) for r in outcomes),
        "query_auc_same_component":dup_evidence,"raw_sha256":{f.stem:digest(f) for f in (p,seal,path)},
        "n":len(outcomes),"meetings":len(set(docs)),"scores":scores,"penalties":locked["penalties"],
        "mean_union_minimum":dict(zip(map(str,DEPTHS),np.mean([r["union_minimum"] for r in outcomes],axis=0).tolist())),
        "learned_32_paired":diffs,"advance_to_generation":promotion})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="phase",required=True)
    for mode,fields in (("prepare",("archive","work","root")),("features",("work","root","assets","binding")),
                        ("choose",("work",)),("test",("work","output"))):
        sub = stages.add_parser(mode)
        for f in fields:
            sub.add_argument(f,type=Path)
        if mode=="features":
            sub.add_argument("--part",required=True,choices=tuple(SPLITS))
    a=cli.parse_args()
    if a.phase=="prepare":
        prepare(a.archive,a.work,a.root)
    elif a.phase=="features":
        features(a.work,a.root,a.assets,a.binding,a.part)
    elif a.phase=="choose":
        choose(a.work)
    else:
        test(a.work,a.output)

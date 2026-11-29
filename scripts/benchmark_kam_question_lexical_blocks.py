#!/usr/bin/env python3
"""Rank every eligible block from visible question text and train-only word statistics."""
import argparse
from collections import Counter
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from kam_adapter_preservation import digest
from kam_math_kl_protocol import write_json
from kam_paired_evidence_metrics import continuous_interval, family_components
from audit_kam_natural_data import words
from prepare_kam_query_routing_fit import BLOCK,template
from probe_kam_question_route_frontier import collect_panels,terms

PROTOCOL="kam-blind-question-lexical-blocks-v1"


def eligible(width):
    return range(1,(width-1)//BLOCK-1)


def question_terms(tokenizer,tokens,lead,tail):
    assert tokens[-len(tail):]==tail
    end=len(tokens)-len(tail)
    cuts=[i for i in range(end-512,end-len(lead)) if tokens[i:i+len(lead)]==lead]
    assert len(cuts)==1
    return terms(tokenizer.decode(tokens[cuts[0]+len(lead):end]))


def key_terms(tokenizer,tokens):
    blocks=eligible(len(tokens))
    return [Counter(w for w in words(text) if len(w)>2) for text in tokenizer.batch_decode(
        [tokens[i*BLOCK:(i+1)*BLOCK] for i in blocks],clean_up_tokenization_spaces=False)]


def fit_weights(tokenizer,training):
    corpus=[b for pair in training for b in key_terms(tokenizer,pair["00"]["ids"])]
    freqs=Counter(w for block in corpus for w in block)
    mean_len=float(np.mean([sum(x.values()) for x in corpus]))
    doc_count=len(corpus)
    weights={w:math.log1p((doc_count-n+.5)/(n+.5)) for w,n in freqs.items()}
    return weights,mean_len,doc_count


def rank(query,blocks,weights,length,n_docs):
    # The key tokens and question are the only input to either score.
    unk=math.log1p((n_docs+.5)/.5)
    values=[]
    for i,counts in enumerate(blocks,start=1):
        terms_here=query & counts.keys()
        norm=1.2*(.25+.75*sum(counts.values())/length)
        bm25=sum(weights.get(w,unk)*2.2*counts[w]/(counts[w]+norm) for w in sorted(terms_here))
        values.append((i,len(terms_here),bm25))
    return {name:[x[0] for x in sorted(values,key=lambda a:(-a[j],a[0]))]
            for name,j in (("word_overlap",1),("bm25",2))}


def samples(tokenizer,pairs,panels,fit):
    _,before,after=template(tokenizer)
    records, elapsed=[],[]
    for meta,views in zip(pairs,panels,strict=True):
        rows=[]
        for o in (0,1):
            first,second=[views[f"{o}{q}"]["ids"] for q in (0,1)]
            width=len(first)
            assert first[:meta["earliest_query_change"]]==second[:meta["earliest_query_change"]]
            assert set().union(*map(set,meta["block_targets"][o]))<=set(eligible(width))
            start=perf_counter_ns()
            keys=key_terms(tokenizer,first)
            rankings=[rank(question_terms(tokenizer,prompt,before,after),keys,*fit) for prompt in (first,second)]
            elapsed.append((perf_counter_ns()-start)/1e6)
            for q,outputs in enumerate(rankings):
                gold,rival=(set(meta["block_targets"][o][site]) for site in (o^q,1^(o^q)))
                near={k:r for k,r in outputs.items()}
                near["position"]=list(eligible(width))
                near["bm25_other_question"]=rankings[1-q]["bm25"]
                metrics={}
                for name,ordering in near.items():
                    gp=next(j for j,i in enumerate(ordering,start=1) if i in gold)
                    rp=next(j for j,i in enumerate(ordering,start=1) if i in rival)
                    metrics[name]={"gold_rank":gp,"rival_rank":rp}
                rows.append(metrics)
        records.append({"id":meta["id"],"views":rows})
    return records,elapsed


def summarize(pairs,records):
    group=family_components(pairs)
    outputs={}
    for method in records[0]["views"][0]:
        hits=np.asarray([[(r[method]["gold_rank"]<=5,r[method]["rival_rank"]<=5) for r in p["views"]]
                         for p in records],dtype=float)
        ranks=np.asarray([[(r[method]["gold_rank"],r[method]["rival_rank"]) for r in p["views"]]
                          for p in records],dtype=float)
        result={"gold_at_5":float(hits[:,:,0].mean()),"rival_at_5":float(hits[:,:,1].mean()),
                "head_independent_preference":continuous_interval((hits[:,:,0]-hits[:,:,1]).mean(axis=1)[None,:],group),
                "gold_at_1":float((ranks[:,:,0]==1).mean()),"median_gold_rank":float(np.median(ranks[:,:,0]))}
        outputs[method]=result
    return outputs


def run(root,work):
    tok,files,panels=collect_panels(root,work)
    fit=fit_weights(tok,panels["fit-4k"][1])
    results={}
    for label,(cases,frames) in panels.items():
        records,elapsed=samples(tok,cases,frames,fit)
        results[label]={"statistics":summarize(cases,records),"results":records,
                        "two_question_same_prefix_cpu_ms":np.quantile(elapsed,[.5,.95]).tolist()}
    def clears(label):
        r=results[label]["statistics"]["bm25"]
        return r["gold_at_5"]>=.4 and r["head_independent_preference"]["mean_delta"]>=.10
    write_json(work/"question-route-lexical-blocks.json",{"protocol":PROTOCOL,"parent_sha256":[digest(p) for p in files],
        "idf_training_blocks":fit[2],"results":results,
        "both_original_8k_pass":all(clears(x) for x in ("native-original-8k","2wiki-8k"))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("work",type=Path)
    a=p.parse_args()
    run(a.root,a.work)

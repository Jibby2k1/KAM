"""Evaluate source-link classifiers and frozen duplicate-aware document reads."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from features import FEATURES, document, features
from models import LEX, SEEDS, cutoff, indicators, scores, train
from panel import file_sha, prepare, train_input, vectorizer

FILES=("PROTOCOL.md","features.py","models.py","panel.py","study.py")
TEMPERATURES=(1.,2.,4.,8.,16.)
ROOT=Path(__file__).resolve().parent


def pins(raw):
    return dict(source={p.name:file_sha(p) for p in sorted(raw.glob("*.parquet"))},
                script={n:file_sha(ROOT/n) for n in FILES})


def write(path,value):
    with path.open("x") as f:
        json.dump(value,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


def calibrated_fit(raw,path):
    docs,pairs,y,ambiguous=train_input(raw/"train.parquet")
    text_geo=[document(value) for value in docs]
    x=features(text_geo,pairs)
    trained=train(x,y)
    document.cache_clear()
    del text_geo
    encoder=vectorizer(docs)
    rows,geo,edge,cases,scope=prepare(raw/"dev.parquet",docs,encoder)
    dev_y=np.array([rows[i]["source"]==rows[j]["source"] for i,j in edge],dtype=bool)
    p=scores(features(geo,edge),trained)
    cuts={key:cutoff(pr,dev_y) for key,pr in p.items()}
    dev={key:indicators(pr,dev_y,cuts[key]) for key,pr in p.items()}
    lex=max((f"lex-{idx}" for idx in LEX),key=lambda name:dev[name]["recall"])
    learn=max(("linear","silu"),key=lambda name:dev[name]["recall"])
    original_scores=np.array([c["scores"][:2] for c in cases])
    difference=original_scores[:,1]-original_scores[:,0]
    temp=min(TEMPERATURES,key=lambda k:np.logaddexp(0,k*difference).mean())
    assert len(cases)>=25, "development coverage inadequate"
    write(path,dict(trained=trained,cuts=cuts,selected=dict(lexical=lex,learned=learn,temperature=temp),
                    dev=dev,prep=scope,fit_pairs=len(pairs),ambiguous=ambiguous,
                    dev_panels=len(cases), features=FEATURES, **pins(raw)))


def grouping(link,threshold,which):
    """Agglomerative complete or single link at a fixed edge threshold."""
    groups=[(i,) for i in range(len(link))]
    while len(groups)>1:
        best=None
        for i,j in combinations(range(len(groups)),2):
            adjacent=link[np.ix_(groups[i],groups[j])]
            score=float(adjacent.min() if which=="complete" else adjacent.max())
            if score>=threshold and (best is None or score>best[0]):
                best=(score,i,j)
        if best is None:
            break
        _,i,j=best
        groups[i]=groups[i]+groups[j]
        groups.pop(j)
    return groups


def retrieval(score,groups,temperature):
    weights=np.exp(temperature*(score-score.max()))
    for group in groups:
        weights[np.asarray(group,dtype=int)]/=len(group)
    prob=weights/weights.sum()
    return float(-np.log(prob[0])),float(prob[0]==prob.max())/sum(prob==prob.max())


def interval(values,periods):
    pools=[values[periods==k] for k in sorted(set(periods))]
    rng=np.random.default_rng(13014)
    boot=sum(a[rng.integers(len(a),size=(20000,len(a)))].sum(1) for a in pools)/len(values)
    return dict(effect=float(np.mean(values)), lo=float(np.quantile(boot,.025)),
                hi=float(np.quantile(boot,.975)), periods={k:float(values[periods==k].mean()) for k in sorted(set(periods))})


def evaluate_panel(rows,docs,cases,config):
    all_indices=sorted({tuple(sorted((i,j))) for case in cases for i,j in combinations(case["indices"],2)})
    position={pair:i for i,pair in enumerate(all_indices)}
    p=scores(features(docs,all_indices),config["trained"])
    selected=config["selected"]
    rules={"flat":None,"exact":None,"oracle":None,"lexical":selected["lexical"],
           "learned":selected["learned"],"connected":selected["learned"]}
    for seed in SEEDS:
        rules[f"learned-{seed}"]=f"silu-{seed}" if selected["learned"]=="silu" else "linear"
    output=[]; edge_diagnostics=[]
    for item in cases:
        record=dict(period=item["period"])
        for design,slots in [("clean",(0,1)),("repeated",(0,1,2)),("distinct",(0,1,3))]:
            indices=[item["indices"][i] for i in slots]
            score=np.array([item["scores"][i] for i in slots])
            actual=np.array([rows[i]["source"] for i in indices])
            checks={}
            for rule,reference in rules.items():
                links=np.zeros((len(indices),len(indices)))
                for i,j in combinations(range(len(indices)),2):
                    a,b=indices[i],indices[j]
                    original=tuple(sorted((a,b)))
                    if rule=="flat":
                        predicted=0.
                    elif rule=="exact":
                        predicted=float(rows[a]["text"]==rows[b]["text"])
                    elif rule=="oracle":
                        predicted=float(actual[i]==actual[j])
                    else:
                        predicted=p[reference][position[original]]
                    links[i,j]=links[j,i]=predicted
                boundary=.5 if reference is None else config["cuts"][reference]
                groups=grouping(links,boundary,"single" if rule=="connected" else "complete")
                loss,acc=retrieval(score,groups,selected["temperature"])
                assigned={i:g for g,group in enumerate(groups) for i in group}
                false_merge=any(len(set(actual[list(group)]))>1 for group in groups)
                missed=any(actual[i]==actual[j] and assigned[i]!=assigned[j]
                           for i,j in combinations(range(len(indices)),2))
                checks[rule]=dict(loss=loss,acc=acc,false_merge=false_merge,missed_true=missed)
            record[design]=checks
        a,b,c,d=item["indices"]
        repeated=position[tuple(sorted((b,c)))]
        comparison=position[tuple(sorted((b,d)))]
        edge_diagnostics.append([float(p["lex-0"][repeated]),float(p["silu"][repeated]),
                                 float(p["lex-0"][comparison]),float(p["silu"][comparison])])
        output.append(record)
    priors=np.array([x["period"] for x in output])
    def col(world,policy,metric):
        return np.array([r[world][policy][metric] for r in output])
    conditions={world:{rule:{metric:float(col(world,rule,metric).mean())
                       for metric in ("loss","acc","false_merge","missed_true")}
                       for rule in rules} for world in ("clean","repeated","distinct")}
    primary=interval(col("repeated","lexical","loss")-col("repeated","learned","loss"),priors)
    safety=interval(col("distinct","learned","loss")-col("distinct","flat","loss"),priors)
    clean=interval(col("clean","learned","loss")-col("clean","flat","loss"),priors)
    oracle=interval(col("repeated","flat","loss")-col("repeated","oracle","loss"),priors)
    vs_flat=interval(col("repeated","flat","loss")-col("repeated","learned","loss"),priors)
    n=dict(Counter(priors))
    qualified=(len(cases)>=100 and len(n)>=2 and min(n.values())>=25)
    passed=(qualified and primary["effect"]>=.02 and primary["lo"]>0 and safety["hi"]<=.01
            and conditions["distinct"]["learned"]["false_merge"]<=.01)
    return dict(conditions=conditions,primary=primary,safety=safety,clean=clean,oracle=oracle,vs_flat=vs_flat,
                sample=n,enough_panels=qualified,passes=passed,geometry=edge_diagnostics)


def held(raw,seal,path):
    frozen=json.loads(seal.read_text())
    hashes=pins(raw)
    assert all(frozen[k]==v for k,v in hashes.items())
    texts,*_=train_input(raw/"train.parquet")
    # Use every original development text to guard exact body overlap.
    import pyarrow.parquet as pq
    from features import normalized
    dev_texts={normalized(t) for t in pq.read_table(raw/"dev.parquet",columns=["article"])["article"].to_pylist()}
    encoder=vectorizer(texts)
    rows,docs,edge,cases,scope=prepare(raw/"held.parquet",texts,encoder,dev_texts)
    y=np.array([rows[a]["source"]==rows[b]["source"] for a,b in edge],dtype=bool)
    p=scores(features(docs,edge),frozen["trained"])
    edge_scores={k:indicators(values,y,frozen["cuts"][k]) for k,values in p.items()}
    result=evaluate_panel(rows,docs,cases,frozen)
    write(path,dict(results=result,links=edge_scores,scope=scope,seal=file_sha(seal),
                    selected=frozen["selected"],**hashes))


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("fit","held"))
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--seal",type=Path)
    args=p.parse_args()
    if args.mode=="fit":
        calibrated_fit(args.raw,args.output)
    else:
        assert args.seal
        held(args.raw,args.seal,args.output)

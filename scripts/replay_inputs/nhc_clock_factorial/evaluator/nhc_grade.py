"""Grade frozen issuer-time scores with held source grouping."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from nhc_reader import ARMS, CUTOFFS, PANELS, ROLES, SEEDS, digest, geometry, lock, read, write

CLASSES=("changed","stable")
BOOTSTRAP=8192
BOOTSTRAP_SEED=54036937


def indexed(values,key):
    result={r[key]:r for r in values}
    assert len(result)==len(values)
    return result


def points(y,x,score):
    assert y["pair_id"]==x["pair_id"]==score["pair_id"] and y["block"]==x["block"]==score["block"]
    left=indexed(y["views"],"id")
    shown=indexed(x["views"],"id")
    scored=indexed(score["views"],"id")
    assert len(shown)==32 and set(left)==set(shown)==set(scored)
    indexed_storm={}
    for key,source in shown.items():
        true=left[key]
        inferred=scored[key]
        assert true["source_class"] in CLASSES and true["correct_sign"] in (-1,1)
        assert true["expected"]=="AB"[int(true["correct_sign"]*source["alignment"]<0)]
        assert set(inferred)=={"id","raw_ab","tokens"} and 0<inferred["tokens"]<=2048
        assert len(inferred["raw_ab"])==2 and np.isfinite(inferred["raw_ab"]).all()
        a,b=inferred["raw_ab"]
        z=(a-b)*true["correct_sign"]*source["alignment"]
        indexed_storm.setdefault(source["storm_slot"],[]).append((source,true,z))
    record={}
    for rows in indexed_storm.values():
        labels={truth["source_class"] for _,truth,_ in rows}
        assert len(labels)==1 and len(rows)==16
        tag=next(iter(labels))
        pattern={}
        for context,true,value in rows:
            k=(context["question"],context["cutoff"],context["record_order"],context["option_order"])
            assert k not in pattern
            pattern[k]=value
        cells={}
        for question,cutoff,order in product(ROLES,CUTOFFS,(0,1)):
            a,b=(pattern[question,cutoff,order,o] for o in (0,1))
            cells[question,cutoff,order]=(a+b)/2
        support=np.array([m for (r,_,_),m in cells.items() if r=="support"])
        numeric=np.array([m for (r,_,_),m in cells.items() if r=="wind_value"])
        valid_docs={t["correct_document"] for _,t,_ in rows}
        amounts={t["correct_wind_kt"] for _,t,_ in rows}
        assert len(valid_docs)==2 and len(amounts)==(2 if tag=="changed" else 1)
        result={"strict_support_both_cutoffs":bool((support>0).all()),
                "strict_value_both_cutoffs":bool((numeric>0).all()),
                "strict_joint_both_cutoffs":bool((support>0).all() and (numeric>0).all()),
                "pooled_support_point_accuracy":float((support>0).mean()),
                "pooled_value_point_accuracy":float((numeric>0).mean()),
                "raw_choice_accuracy":float(np.mean([v>0 for v in pattern.values()])),
                "pooled_support_nll":float(np.logaddexp(0,-support).mean()),
                "pooled_value_nll":float(np.logaddexp(0,-numeric).mean()),
                "raw_ties":sum(v==0 for v in pattern.values()),"pooled_ties":sum(v==0 for v in cells.values())}
        for q,c in product(ROLES,CUTOFFS):
            result[f"{q}_{c}_order_accuracy"]=float(np.mean([cells[q,c,o]>0 for o in (0,1)]))
        assert tag not in record
        record[tag]=result
    assert set(record)==set(CLASSES)
    return record


def panel_rows(false,truth,scores):
    assert set(false)==set(truth)==set(scores)
    return {k:points(truth[k],false[k],scores[k]) for k in false}


def summaries(records):
    summary={}
    for cl in CLASSES:
        rows=[v[cl] for v in records.values()]
        by={}
        for key in rows[0]:
            data=[r[key] for r in rows]
            if key.endswith("ties"):
                by[key]=int(sum(data))
            elif key.startswith("strict"):
                by[key]={"correct":int(sum(data)),"n":len(data),"accuracy":float(np.mean(data))}
            else:
                by[key]=float(np.mean(data))
        summary[cl]=by
    return summary


def sample_points(blocks, rng):
    returns=[]
    for b in sorted(set(blocks)):
        ids=np.flatnonzero(np.asarray(blocks)==b)
        returns.append(ids[rng.integers(0,len(ids),(BOOTSTRAP,len(ids)))])
    return np.concatenate(returns,axis=-1)


def interval(values):
    return np.quantile(values,(.025,.975)).tolist()


def contrasts(data,blind,has_adapters):
    sorted_ids=sorted(blind)
    blocks=[blind[i]["block"] for i in sorted_ids]
    assert len(set(blocks))==8
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    draws=sample_points(blocks,rng)
    seed=rng.integers(0,3,(BOOTSTRAP,3))
    metrics=("strict_joint_both_cutoffs","strict_support_both_cutoffs","strict_value_both_cutoffs")
    out={}
    for c in CLASSES:
        measured={}
        for key in metrics:
            def get(tag):
                return np.array([data[tag][i][c][key] for i in sorted_ids],dtype=np.int8)
            b=get("untouched")
            cell={"untouched":{"point":float(b.mean()),"conditional_interval":interval(b[draws].mean(-1))}}
            if has_adapters:
                delta=np.stack([get(f"kam-{s}")-get(f"dot-{s}") for s in SEEDS])
                paired=delta[seed[:,:,None], draws[:,None,:]].mean((1,2))
                cell["kam_minus_dot"]={"point":float(delta.mean()),"conditional_interval":interval(paired),
                                       "seed_deltas":dict(zip(map(str,SEEDS),delta.mean(1).tolist(),strict=True)),
                                       "favorable_seeds":int((delta.mean(1)>0).sum())}
            measured[key]=cell
        out[c]=measured
    target=out["changed"]["strict_joint_both_cutoffs"]
    admitted={"untouched_floor":target["untouched"]["point"]>=.25}
    if has_adapters:
        delta=target["kam_minus_dot"]
        admitted["adapter_gate"]=delta["point"]>=.10 and delta["conditional_interval"][0]>0 and delta["favorable_seeds"]>=2
    return {"fixed_block_count":8,"source_units":len(sorted_ids),"conditional_draws":BOOTSTRAP,
            "groups":out,"decisions":admitted}


def grade(work):
    pinned=lock(work)
    assert pinned["grade_sha256"]==digest(Path(__file__))
    seal=read(work/"score-seal.json")
    assert not seal["opened_truth"]
    assert seal["generated_sha256"]==digest(work/"generated-projection.json")
    assert seal["trial_lock_sha256"]==digest(work/"trial-lock.json")
    paths={k:work/f"private-{k}.json" for k in seal["raw_score_sha256"]}
    assert all(digest(p)==seal["raw_score_sha256"][k] for k,p in paths.items())
    cuda=seal["backend"]=="cuda"
    assert set(paths)==({"untouched"}|({f"{a}-{s}" for a in ARMS for s in SEEDS} if cuda else set()))
    outputs={k:read(p) for k,p in paths.items()}
    tables={k:{} for k in paths}
    for panel,count in PANELS.items():
        b=work/"blind"/(panel+".json")
        t=work/"truth"/(panel+".json")
        assert digest(b)==pinned["blind"][panel] and digest(t)==pinned["truth"][panel]
        rows=read(b)
        assert geometry(rows,count)==pinned["counts"][panel]
        blind=indexed(rows,"pair_id")
        truth=indexed(read(t),"pair_id")
        scores={k:panel_rows(blind,truth,indexed(v["panels"][panel],"pair_id")) for k,v in outputs.items()}
        for k,value in scores.items():
            tables[k][panel]=summaries(value)
        if panel=="test":
            comparisons=contrasts(scores,blind,cuda)
    report={"score_seal_sha256":digest(work/"score-seal.json"),"backend":seal["backend"],
            "comparisons":comparisons,"tables":tables,
            "timing":{k:v["timing"] for k,v in outputs.items()},
            "runtime":{k:v["runtime"] for k,v in outputs.items()},
            "model":{k:v["model"] for k,v in outputs.items()}}
    write(work/"aggregate.json",report)
    print("Graded conditional forecasts, dates and reported value separately.",flush=True)


def fixture():
    x={"pair_id":"generated","block":"fixture","views":[]}
    y={"pair_id":"generated","block":"fixture","views":[]}
    z={"pair_id":"generated","block":"fixture","views":[]}
    for slot,r,c,order,layout in product((0,1),ROLES,CUTOFFS,(0,1),(0,1)):
        name=f"{slot}-{r}-{c}-{order}-{layout}"
        a=1 if layout else -1
        correct=-1 if c=="before" else 1
        score=a*correct*2
        wind=10+(2 if c=="after" and slot==0 else 0)
        x["views"].append({"id":name,"prompt":"Generated fixture","storm_slot":slot,"question":r,
                           "cutoff":c,"record_order":order,"option_order":layout,"alignment":a})
        y["views"].append({"id":name,"source_class":CLASSES[slot],"correct_sign":correct,
                           "expected":"AB"[int(correct*a<0)],
                           "correct_document":"Q" if c=="before" else "T","correct_wind_kt":wind})
        z["views"].append({"id":name,"raw_ab":[score,0],"tokens":18})
    assert geometry([x],1)==32
    before=points(y,x,z)
    assert all(before[f]["strict_joint_both_cutoffs"] for f in CLASSES)
    z["views"][0]["raw_ab"]=[-10,0]
    after=points(y,x,z)
    assert not after["changed"]["strict_joint_both_cutoffs"]
    assert after["stable"]["strict_joint_both_cutoffs"]
    ids={str(i):{"block":f"f-{i//4}"} for i in range(27)}
    assert len(set(x["block"] for x in ids.values()))!=8
    ids={str(i):{"block":f"f-{i%8}"} for i in range(27)}
    result=contrasts({"untouched":{k:before for k in ids}},ids,False)
    assert result["decisions"]["untouched_floor"] and result["groups"]["stable"]["strict_joint_both_cutoffs"]["untouched"]["conditional_interval"]==[1,1]
    print("Complete dual-cutoff layout scoring, stable control and fixed-block resampling verified.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--work",type=Path)
    a=p.parse_args()
    if a.fixture:
        fixture()
    else:
        grade(a.work)

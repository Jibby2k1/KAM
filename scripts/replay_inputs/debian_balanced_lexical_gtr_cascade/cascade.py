#!/usr/bin/env python3
"""CPU replay of single-query lexical-to-GTR routing on the sealed balanced stores."""
import argparse
from collections import Counter
import gzip
import importlib.util
import inspect
from itertools import product
import json
import os
from pathlib import Path
from textwrap import dedent

import numpy as np


ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
BALANCED=BASE/"debian_store_balanced_role_rerender"
GTR=BASE/"debian_balanced_dense_prospective"
PRIVATE=ROOT/"restricted"
DESIGN=ROOT/"run-lock.json"
PINS={
  "ranking_result":"62d7dca9e3d7961cb979ba30f992743aa2a67f1a9b4ae8a5d3702bd729c46cf4",
  "ranking_seal":"2161395a2cfb73f1dd3ca4fe620f053eda87ca51283f2163f60376672d39d4ed",
  "ranking_input":"081adb6b4413710ca51b40706611d4b698b54d9cdf12cebc1c637e5b29ae1ca7",
  "balanced_label":"15a65696855f365ff738f7a6c87bbe3ad9fa8128a00455d757e9116755d80a1f",
  "balanced_preparation":"ee052402eba7bf628691c46ec20b364ec1074565146e69eb1c6c734b627c72c0",
  "balanced_lexical":"ea0811984a4309f8c9e6042369e8cc541e51d2c895a617ce6565caee876d252d",
  "balanced_source":"dfb684e576372eec1cb89360d29a76fe40ef965f3ec3a5a2a38b5c1357b83e9b",
  "development_group_sidecar":"9d3ae7746283a236e595de61a97d80feb4ccd945d64d34981e45de5c8b4a621c",
}
BLOCKS={"discovery":(0,1),"late_role_purged":(3,4)}
GAPS=(0,.001,.002,.004,.008,.012,.016,.024,.032,.050,.075,.100,.200)
COVERAGES=(0,.15,.25,.35,.50,.65)
BUDGETS=(0,25,50,75,100)
N_BOOT=12000
SEED=20261201


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def apis():
    balanced=module("balanced_source",BALANCED/"balanced_rerender.py")
    store,lex,roster,_=balanced.dependencies()
    assert lex.digest(BALANCED/"balanced_rerender.py")==PINS["balanced_source"]
    checks=[(GTR/"balanced-dense-aggregate.json","ranking_result"),(GTR/"rank-seal.json","ranking_seal"),
            (BALANCED/"restricted/blind-inputs.json.gz","ranking_input"),
            (BALANCED/"preparation-receipt.json","balanced_preparation"),(BALANCED/"lexical-seal.json","balanced_lexical")]
    for path,key in checks:
        assert lex.digest(path)==PINS[key]
    return balanced,store,lex,roster


def freeze(lex):
    assert not DESIGN.exists() and not PRIVATE.exists()
    spec={
      "protocol":"kam-ld06-debian-balanced-lexical-to-gtr-cascade-v1",
      "source_sha256":lex.digest(Path(__file__)),"dependency_pins":PINS,
      "prediction_source":"Already sealed CPU lexical and local frozen GTR top-one predictions of the exact 81 discovery and 80 later balanced stores. No source/profile/text changes or GPU forwards.",
      "features":["Relative top-two lexical reciprocal rank fusion gap, first share minus second divided by first",
                  "Boolean BM25 and character-trigram winner agreement under stable opaque tie order",
                  "Fraction of distinct normalized query tokens appearing in the lexical winner's existing metadata profile"],
      "rule":"Independently call dense when relative gap < selected gap, or coverage < selected coverage, or selected agreement check finds disagreement. Otherwise use lexical. No identity, cutoff, role, label, timing, or other query enters the call function.",
      "gaps":list(GAPS),"coverages":list(COVERAGES),"require_winner_agreement":[False,True],
      "budgets_percentage":[*BUDGETS],"calibration":"Discovery only. For each budget retain if discovery role calls fit, maximize strict opposing pairs with all four rank-one decisions correct, then minimize calls, then deterministic lexicographic rule order by agreement flag, gap, coverage. 0 and 100 full controls.",
      "later":"Apply frozen discovery choices as-is to later cohort. Primary is early-selected 50% policy. Report later call fraction and whether within five percentage points of later all-GTR by strict both-role/both-date rank one. The other budgets are frozen frontier checks, with no later selection.",
      "uncertainty":"Paired component bootstrap within later only. Connect episodes sharing a registered target or sham coalesced family, sample connected components with replacement, reweight by drawn sizes, 12,000 fixed-seed draws. Conditional on one publication block; ignores shared wider writer observations and does not imply independent transfer.",
      "bootstrap_draws":N_BOOT,"bootstrap_seed":SEED,
      "cost_model":"Current historical balanced-run p50 warm component at each cutoff. All cascade calls pay lexical; dispatched calls additionally pay frozen dense time. Average weighted by actual role-query dispatches. Component-sum planning estimate, not a timing distribution. Stable unchanged controls reported separately from call budget.",
      "optional_oracle":"Retrospective label-aware minimum dense calls per solvable strict opposing pair and attainable count at 50% total calls. No role labels enter real inference, and oracle does not select thresholds.",
      "zero_new_gpu_fit_or_evaluation_calls":True,
    }
    lex.write_new(DESIGN,spec)


def design(lex):
    a=lex.read(DESIGN)
    assert a["source_sha256"]==lex.digest(Path(__file__)) and a["dependency_pins"]==PINS
    return a


def feature_function(lex):
    body=dedent(inspect.getsource(lex.Index.retrieve))
    anchor='    orders = (np.argsort(-rrf, kind="stable")'
    assert body.count(anchor)==1
    prefix=body[:body.index(anchor)]
    tail='''    order = np.argsort(-rrf, kind="stable")
    a, b = order[:2]
    gap = (rrf[a] - rrf[b]) / rrf[a]
    return order, (float(gap), bool(bm25_order[0] == gram_order[0]))
'''
    ctx=dict(vars(lex))
    exec(compile(prefix+tail,"frozen-lexical-gap-features","exec"),ctx)
    return ctx["retrieve"]


def features(balanced,store,lex):
    design(lex)
    blind=balanced.projection(lex,"blind-inputs.json.gz")
    seal=lex.read(GTR/"rank-seal.json")
    path=GTR/"restricted/ranks.json.gz"
    assert lex.digest(path)==seal["raw_rank_and_timing_sha256"]
    prior=lex.read_gzip(path)["requests"]
    old,_=balanced.sealed(lex,"lexical","ranks.json.gz")
    assert set(blind["queries"])==set(prior)==set(old)
    index_type=store.local_index(lex)
    assess=feature_function(lex)
    pools={}
    for scope,d in blind["stores"].items():
        cut=d["cutoff"]
        candidates=sorted(d["permuted_candidates"])
        profiles=blind["profiles"][str(cut)]["metadata"]
        pools[scope]=(index_type({cid:profiles[cid] for cid in candidates}),cut,candidates,profiles)
    rows={block:{} for block in BLOCKS}
    for qid,(scope,words) in blind["queries"].items():
        index,cut,ids,profiles=pools[scope]
        order,(gap,agree)=assess(index,words)
        picked=[ids[i] for i in order[:128]]
        assert picked==prior[qid]["lexical"]==old[qid]["authored_metadata"]
        current=prior[qid]
        assert current["cutoff"]==cut and current["scope"]==scope
        qset,sset=set(words),set(profiles[picked[0]][0])
        coverage=len(qset&sset)/len(qset)
        assert 0<=gap<=1 and 0<=coverage<=1
        block=next(name for name,cuts in BLOCKS.items() if cut in cuts)
        rows[block][qid]={"values":[gap,agree,coverage],"top":[picked[0],current["dense"][0]],"cutoff":cut}
    return rows


def family_projection(lex,roster,cases):
    side=lex.SIDECAR/"development-scorer-sidecar.jsonl.gz"
    receipt=lex.SIDECAR/"aggregate-receipt.json"
    assert lex.digest(receipt)==roster.SIDECAR_SHA
    assert lex.digest(side)==PINS["development_group_sidecar"]
    pin=lex.read(receipt)["phases"]["development"]
    assert pin["sidecar_sha256"]==PINS["development_group_sidecar"]
    all_rows,subset=set(),{}
    with gzip.open(side,"rb") as stream:
        for raw in stream:
            obj=json.loads(raw)
            key=obj["case_id"]
            assert key not in all_rows
            all_rows.add(key)
            if key in cases:
                subset[key]=[obj["target_group_id"],obj["sham_group_id"]]
    assert set(subset)==set(cases) and len(all_rows)==pin["joined_case_count"]
    return subset


def prepare(balanced,store,lex,roster):
    values=features(balanced,store,lex)
    assert lex.digest(BALANCED/"restricted/labels.json.gz")==PINS["balanced_label"]
    truth=balanced.projection(lex,"labels.json.gz")
    families=family_projection(lex,roster,truth)
    inputs={block:{} for block in BLOCKS}
    for case,record in truth.items():
        block=record["block"]
        inputs[block][case]={"roles":record["roles"],"family_bindings":families[case]}
    PRIVATE.mkdir(mode=0o700)
    hashes={}
    for name in BLOCKS:
        assert {r["query"] for row in inputs[name].values() for views in row["roles"].values() for r in views}==set(values[name])
        for mode,projection in (("features",values[name]),("labels",inputs[name])):
            fname=mode+"-"+name+".json.gz"
            hashes[fname]=lex.write_new(PRIVATE/fname,projection,compressed=True)
    lex.write_new(ROOT/"preparation-receipt.json",{"run_lock_sha256":lex.digest(DESIGN),"blocked_file_sha256":hashes,
        "no_rank_and_score_changes":True,"lexical_top128_exact_match_count":sum(map(len,values.values()))})


def load_block(lex,block):
    prep=lex.read(ROOT/"preparation-receipt.json")
    assert prep["run_lock_sha256"]==lex.digest(DESIGN)
    values=[]
    for mode in ("features","labels"):
        name=mode+"-"+block+".json.gz"
        file=PRIVATE/name
        assert lex.digest(file)==prep["blocked_file_sha256"][name]
        values.append(lex.read_gzip(file))
    return values


def call(values,rule):
    gap,agreement,coverage=values
    return (gap<rule["gap"] or coverage<rule["coverage"] or (rule["require_agreement"] and not agreement)
            if rule["kind"]=="sparse_confidence" else rule["kind"]=="all_gtr")


def summarize(values,cases,rule):
    results=[]
    usage=Counter()
    anchors=Counter()
    for key,row in sorted(cases.items()):
        complete=True
        all_gtr=True
        all_lex=True
        event_calls=0
        chosen_need=0
        solvable=True
        for role,views in row["roles"].items():
            if role=="unchanged":
                anchors["total"]+=1
                anchors["correct"]+=all(values[v["query"]]["top"][int(call(values[v["query"]]["values"],rule))]==v["candidate"] for v in views)
                anchors["dense_calls"]+=sum(call(values[v["query"]]["values"],rule) for v in views)
                continue
            assert len(views)==2
            for view in views:
                record=values[view["query"]]
                take=call(record["values"],rule)
                cutoff=record["cutoff"]
                usage[cutoff,"calls"]+=1
                usage[cutoff,"dense"]+=take
                event_calls+=take
                lex_hit,dense_hit=[pred==view["candidate"] for pred in record["top"]]
                complete &= dense_hit if take else lex_hit
                all_gtr &= dense_hit
                all_lex &= lex_hit
                solvable &= lex_hit or dense_hit
                chosen_need+=not lex_hit and dense_hit
        results.append({"case":key,"correct":bool(complete),"lexical":bool(all_lex),"dense":bool(all_gtr),"dense_calls":event_calls,
                        "oracle_calls_if_solvable":chosen_need if solvable else None})
    assert sum(count for (c,metric),count in usage.items() if metric=="calls")==4*len(cases)
    return results,usage,anchors


def keys(rule):
    return rule.get("require_agreement",False),rule.get("gap",0),rule.get("coverage",0),rule["kind"]


def selection(lex):
    design(lex)
    values,cases=load_block(lex,"discovery")
    assert len(cases)==81 and all(row["cutoff"] in BLOCKS["discovery"] for row in values.values())
    options=[{"kind":"all_lexical"},{"kind":"all_gtr"}]
    options += [{"kind":"sparse_confidence","gap":gap,"coverage":cover,"require_agreement":agree}
                for gap,cover,agree in product(GAPS,COVERAGES,(False,True))]
    frontier=[]
    for rule in options:
        rows,_,_=summarize(values,cases,rule)
        pairs=sum(row["correct"] for row in rows)
        calls=sum(row["dense_calls"] for row in rows)
        frontier.append((rule,pairs,calls))
    picked={}
    available=4*len(cases)
    for budget in BUDGETS:
        if budget in (0,100):
            target="all_lexical" if budget==0 else "all_gtr"
            best=next(item for item in frontier if item[0]["kind"]==target)
        else:
            best=min((item for item in frontier if 100*item[2]<=budget*available),
                     key=lambda item:(-item[1],item[2],keys(item[0])))
        rule,correct,calls=best
        picked[str(budget)]={"rule":rule,"early_strict_pairs":correct,"early_dense_calls":calls,"early_total_role_calls":available}
    lex.write_new(ROOT/"early-selection.json",{"run_lock_sha256":lex.digest(DESIGN),"preparation_receipt_sha256":lex.digest(ROOT/"preparation-receipt.json"),
        "choice_by_discovery_dense_budget_percentage":picked,"positive_label_blocks_opened":["discovery"],"rules_tested":len(frontier)})


def paired_component_indices(cases):
    parent={case:case for case in cases}
    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    seen={}
    for case in sorted(cases):
        for family in cases[case]["family_bindings"]:
            first=seen.setdefault(family,case)
            parent[root(case)]=root(first)
    return {case:root(case) for case in cases}


def bootstrap(cases,rows,reference,seed):
    ids=paired_component_indices(cases)
    accum={}
    for row in rows:
        cid=ids[row["case"]]
        if cid not in accum:
            accum[cid]=[0,0]
        accum[cid][0]+=int(row["correct"])-int(row[reference])
        accum[cid][1]+=1
    array=np.asarray([accum[key] for key in sorted(accum)],dtype=np.int64)
    rng=np.random.default_rng(seed)
    indices=rng.integers(len(array),size=(N_BOOT,len(array))) if len(array)>1 else np.zeros((N_BOOT,1),dtype=np.int64)
    counts=array[indices].sum(axis=1)
    pcts=100*counts[:,0]/counts[:,1]
    return {"component_count":len(array),"max_component_size":int(array[:,1].max()),
            "conditional_95_percentile_percentage_point_interval":np.percentile(pcts,[2.5,97.5]).tolist()}


def outcome(lex,block,values,cases,rule):
    assert all(v["cutoff"] in BLOCKS[block] for v in values.values())
    rows,used,anchors=summarize(values,cases,rule)
    n=len(rows)
    calls=sum(v["dense_calls"] for v in rows)
    ref=lex.read(GTR/"balanced-dense-aggregate.json")
    static=ref["ranked_support"][block]
    assert sum(v["lexical"] for v in rows)==static["lexical"]["1"]["both_roles_both_dates"]
    assert sum(v["dense"] for v in rows)==static["dense"]["1"]["both_roles_both_dates"]
    effect={}
    for i,base in enumerate(("lexical","dense")):
        tally=Counter(("both" if row[base] else "cascade_only") if row["correct"] else ("reference_only" if row[base] else "neither") for row in rows)
        details={"contingency":tally,"percentage_point_change":100*(tally["cascade_only"]-tally["reference_only"])/n}
        if block=="late_role_purged":
            details["paired_family_interval"]=bootstrap(cases,rows,base,SEED+i)
        effect[base]=details
    prior=ref["warmed_batch_one_ms_by_cutoff"]
    estimates={"observed_components_ms_per_role_query":{
        "all_lexical":sum(used[c,"calls"]*prior[str(c)]["lexical"]["p50"] for c in BLOCKS[block])/(4*n),
        "all_gtr":sum(used[c,"calls"]*prior[str(c)]["dense"]["p50"] for c in BLOCKS[block])/(4*n),
        "lexical_first_cascade":sum(used[c,"calls"]*prior[str(c)]["lexical"]["p50"]+used[c,"dense"]*prior[str(c)]["dense"]["p50"] for c in BLOCKS[block])/(4*n)},
        "scope":"Historical warmed median component planning arithmetic; a mean of component proxies weighted by dispatched queries."}
    if rule["kind"]=="all_gtr":
        estimates["observed_components_ms_per_role_query"]["lexical_first_cascade"]=estimates["observed_components_ms_per_role_query"]["all_gtr"]
    available=Counter(v["oracle_calls_if_solvable"] for v in rows if v["oracle_calls_if_solvable"] is not None)
    left=2*n
    oracle=0
    for cost in sorted(available):
        take=min(available[cost],left//cost) if cost else available[0]
        left-=take*cost
        oracle+=take
    return {"strict_both_roles_both_dates":sum(v["correct"] for v in rows),"paired_cases":n,
            "dense_calls":calls,"role_calls":4*n,"role_call_percent":100*calls/(4*n),
            "calls_by_cutoff":{str(c):{kind:used[c,kind] for kind in ("calls","dense")} for c in BLOCKS[block]},
            "anchored_stable_controls":anchors,"comparisons":effect,"latency_budget_estimate":estimates,
            "label_aware_top_one_oracle_at_50pct":{"solvable_pairs_by_minimum_dense_calls":{str(c):v for c,v in available.items()},
                                                    "oracle_strict_pairs":oracle}}


def final_score(lex,out):
    design(lex)
    fit=lex.read(ROOT/"early-selection.json")
    assert fit["run_lock_sha256"]==lex.digest(DESIGN)
    assert fit["preparation_receipt_sha256"]==lex.digest(ROOT/"preparation-receipt.json")
    assert fit["positive_label_blocks_opened"]==["discovery"]
    early,early_lab=load_block(lex,"discovery")
    late,late_lab=load_block(lex,"late_role_purged")
    assert len(early_lab)==81 and len(late_lab)==80
    grid={}
    for pct,picked in fit["choice_by_discovery_dense_budget_percentage"].items():
        rule=picked["rule"]
        before=outcome(lex,"discovery",early,early_lab,rule)
        after=outcome(lex,"late_role_purged",late,late_lab,rule)
        assert before["strict_both_roles_both_dates"]==picked["early_strict_pairs"]
        assert before["dense_calls"]==picked["early_dense_calls"]
        grid[pct]={"locked_rule":rule,"discovery":before,"later_descriptive":after}
    target=grid["50"]["later_descriptive"]
    n=target["paired_cases"]
    got=target["strict_both_roles_both_dates"]
    baseline=grid["100"]["later_descriptive"]["strict_both_roles_both_dates"]
    cost_ok=2*target["dense_calls"]<=target["role_calls"]
    quality_ok=100*(got-baseline)>=-5*n
    lex.write_new(out,{"protocol":design(lex)["protocol"],"run_lock_sha256":lex.digest(DESIGN),
        "early_only_threshold_selection_sha256":lex.digest(ROOT/"early-selection.json"),
        "lexical_top128_exact_match_count":lex.read(ROOT/"preparation-receipt.json")["lexical_top128_exact_match_count"],
        "frontier_for_early_frozen_budget_choices":grid,
        "registered_later_half_budget_gate":{"call_cap_met":cost_ok,"within_five_points_all_gtr":quality_ok,"overall_pass":cost_ok and quality_ok},
        "scope":"Inference-rule replay on two already assessed development blocks. Thresholds are selected on discovery. Later paired role-family resampling remains conditional on that block and shared wider writer construction. Semantic uniqueness and unseen final generalization remain unqualified.",
        "new_gpu_or_model_calls":0,"new_source_or_natural_evaluation_access":0})


def main():
    assert __debug__
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","prepare","calibrate","score"))
    p.add_argument("--output",type=Path,default=ROOT/"aggregate-receipt.json")
    args=p.parse_args()
    balanced,store,lex,roster=apis()
    if args.stage=="freeze":
        freeze(lex)
    elif args.stage=="prepare":
        prepare(balanced,store,lex,roster)
    elif args.stage=="calibrate":
        selection(lex)
    else:
        final_score(lex,args.output)


if __name__=="__main__":
    main()

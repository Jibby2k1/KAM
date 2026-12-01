"""Score authenticated TabFact pairs locally using both published denominators."""
from argparse import ArgumentParser
from collections import Counter
from math import fsum,isfinite
from pathlib import Path
import sys

import numpy as np

BASE=Path(__file__).resolve().parent
STAGE=BASE/"stage-v1"
sys.path.insert(0,str(STAGE))
from common import digest, models, name, read, settings, write


def views(logits):
    assert len(logits)==2 and all(len(p)==2 and all(isfinite(x) for x in p) for p in logits)
    return (logits[0][0]-logits[0][1],logits[1][1]-logits[1][0])


def pool(v):
    return fsum(v)/2


def hit(score,gold):
    return (score>0 and gold==1) or (score<0 and gold==0)


def grouped(delta,groups,plan):
    cfg=plan["decision"]
    idx,counts=np.unique(groups,return_counts=True)
    v=np.stack([delta[:,groups==g].sum(1) for g in idx],axis=1)
    rng=np.random.default_rng(cfg["seed"])
    seeds,nc=delta.shape[0],len(idx)
    sd=rng.integers(seeds,size=(cfg["bootstrap_draws"],seeds))
    cg=rng.integers(nc,size=(cfg["bootstrap_draws"],nc))
    res=v[sd[:,:,None],cg[:,None,:]].sum(axis=(1,2))/(counts[cg].sum(1)*seeds)
    return np.quantile(res,[.025,.975]).tolist()


def check_admission(timing,plan):
    t=plan["timing"]
    assert timing["go"] is True and not timing["benchmark_prompts_deserialized_before_timing_pass"]
    assert timing["benchmark_batches_per_model"]==999 and timing["timed_width"]==1768 and timing["batch_size"]==4
    require={name(v) for v in models(plan)}
    assert set(timing["checkpoints"])==require
    x=timing["checkpoints"]
    assert all(len(r["measured_b4_batch_s"])==t["repeats"] and
               r["peak_allocated_mib"]<=t["max_peak_mib"] for r in x.values())
    pred=t["multiplier"]*sum(999*max(r["measured_b4_batch_s"])+r["load_s"]+r["unload_s"] for r in x.values())
    assert abs(timing["projected_main_s"]-pred)<1e-8
    assert abs(timing["projected_all_in_s"]-(timing["preflight_elapsed_s"]+pred+t["decommission_s"]))<1e-8
    assert timing["projected_all_in_s"]<=t["max_projected_all_in_s"]


def evaluate(args):
    plan=settings()
    seal=read(STAGE/"source-seal.json")
    s=read(args.reference/"scorer-seal.json")
    assert digest(args.reference/"gold.json")==s["separate_gold_sha256"]==seal["gold_sha256"]
    assert digest(args.reference/"strata.json")==s["strata_sha256"]
    assert digest(args.majority)==s["majority_val_sha256"]==seal["majority_control_sha256"]
    gold=read(args.reference/"gold.json")
    strata=read(args.reference/"strata.json")
    assert set(gold)==set(strata) and len(gold)==plan["official"]["released_n"]
    all_rows=list(gold)
    idx=np.array([i for i,k in enumerate(all_rows) if gold[k]["legacy_row"]])
    assert len(idx)==plan["official"]["legacy_n"]
    labels=np.array([gold[q]["label"] for q in all_rows])
    groups=np.asarray([gold[all_rows[i]]["component"] for i in idx])
    assert len(set(groups.tolist()))==plan["official"]["analysis_components"]
    key=read(args.run/"terminal.json")
    assert key["status"]=="complete" and key["completed_models"]==7 and key["benchmark_prompts_deserialized"]
    assert key["protocol_sha256"]==digest(STAGE/"protocol.json")
    assert key["admission_sha256"]==digest(args.run/"timing-admission.json")
    check_admission(read(args.run/"timing-admission.json"),plan)
    pins=read(STAGE/"checkpoints.json")["models"]
    accuracy={}
    official_correct={}
    for triple in models(plan):
        ident=name(triple)
        path=args.run/f"output-{ident}.json"
        assert digest(path)==key["outputs"][ident]
        pos=read(path)
        assert pos["checkpoint"]==ident and pos["source_seal_sha256"]==digest(STAGE/"source-seal.json")
        assert pos["archive_adapter_sha256"]==pins[ident]["adapter_sha256"] and pos["runtime_gpu"]==plan["runtime"]["expected_gpu"]
        assert len(pos["timing_s"])==999
        mat=pos["logits_by_pair"]
        assert list(mat)==all_rows
        directions=np.asarray([views(mat[r]) for r in all_rows])
        means=np.asarray([pool(v) for v in directions])
        assert (means==np.asarray([pool(v[::-1]) for v in directions])).all()
        one=np.asarray([[hit(m,label) for m in v] for v,label in zip(directions,labels,strict=True)])
        correct=np.asarray([hit(m,l) for m,l in zip(means,labels,strict=True)])
        legacy=correct[idx]
        official_correct[ident]=legacy.astype(np.float64)
        strat={}
        for category in next(iter(strata.values())):
            vals=[strata[all_rows[i]][category] for i in idx]
            strat[category]={k:{"correct":int(legacy[np.asarray(vals)==k].sum()),"statements":vals.count(k)}
                              for k in sorted(set(vals))}
        accuracy[ident]={"legacy_correct":int(legacy.sum()),"released_correct":int(correct.sum()),
            "legacy_per_label":{str(i):{"correct":int(legacy[labels[idx]==i].sum()),
                 "statements":int((labels[idx]==i).sum())} for i in (0,1)},
            "legacy_order0_correct":int(one[idx,0].sum()),"legacy_order1_correct":int(one[idx,1].sum()),
            "legacy_both_orders_correct":int(one[idx].all(1).sum()),"legacy_ties":int((means[idx]==0).sum()),
            "legacy_metadata_categories":strat,"batch_p50_s":float(np.median(pos["timing_s"])),
            "peak_allocated_mib":pos["peak_allocated_mib"]}
    m=plan["model"]
    diff=np.stack([official_correct[f"{s}-{m['recipe']}-kam"]-official_correct[f"{s}-{m['recipe']}-dot"]
                   for s in m["seeds"]])
    ci=grouped(diff,groups,plan)
    pt=float(diff.mean())
    spread=diff.mean(1).tolist()
    pilot=read(args.majority)
    guess=pilot["fixed_decision"]
    assert pilot["tables"]==1696 and guess==int(pilot["classes"]["1"]>pilot["classes"]["0"])
    return {"experiment":"E149","author_legacy_denominator":len(idx),"author_release_denominator":len(gold),
          "cluster_count":len(set(groups.tolist())),"whole_table_matched_models":accuracy,
          "fixed_validation_majority":{"decision":guess,"legacy_correct":int((labels[idx]==guess).sum()),
                "released_correct":int((labels==guess).sum()),"validation_class_counts":pilot["classes"]},
          "legacy_paired_kam_minus_dot":{"point":pt,"paired_95pct":ci,"per_seed":spread,
                "superiority":pt>=plan["decision"]["minimum_gain_points"]/100 and ci[0]>0 and
                    sum(s>0 for s in spread)>=plan["decision"]["positive_seeds_required"]},
          "pair_semantic_score_invariant_to_view_evaluation_order":True,
          "stage_protocol_sha256":digest(STAGE/"protocol.json"),"task_terminal_sha256":digest(args.run/"terminal.json")}


def fixture():
    r=[[8.0,5.0],[1.0,6.0]]
    d=views(r)
    assert d==(3.0,5.0) and pool(d)==pool(d[::-1])==4.0
    assert hit(4.0,1) and not hit(0.0,1) and not hit(0.0,0) and hit(-1.0,0)
    check=grouped(np.ones((3,6)),np.asarray(["a","a","a","b","c","c"]),settings())
    assert check==[1.,1.]
    return {"original_legacy_and_release_denoms_locked":True,"float_pool_view_permutation_exact":True,
            "zero_tie_incorrect_both_labels":True,"component_size_weighting_fixture":True,"gpu_forwards":0}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reference",type=Path)
    p.add_argument("--majority",type=Path)
    p.add_argument("--run",type=Path)
    p.add_argument("--fixture",action="store_true")
    args=p.parse_args()
    write(args.output,fixture() if args.fixture else evaluate(args))

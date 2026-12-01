"""Join sealed E170 likelihood outputs, frozen components and E164 descriptive baseline."""
from argparse import ArgumentParser
from collections import Counter
from math import exp, expm1, fsum, isfinite
from pathlib import Path

import numpy as np

from common import HERE, checked, digest, plan, require, write
from grade_local import summarize
from runner import assignment_tag, conditions

SEEDS=(731201,731211,731221)
BASE_METRICS=("word_accuracy","word_nll","token_nll")


def validate_summary_record(record,tag,modes,adapter,wire,source,cfg):
    batches=sum((s["rows"]+cfg["batch"]-1)//cfg["batch"] for s in source["width_buckets"])
    require(record["checkpoint"]==tag and record["adapter_sha256"]==adapter and
            record["held_wire_sha256"]==wire and set(record["by_mode"])==set(record["seconds_by_mode"])==set(modes) and
            record["batches_by_mode"]=={m:batches for m in modes} and
            all(isfinite(x) and x>0 for x in record["seconds_by_mode"].values()) and
            max(record["peak"].values())<=cfg["timing"]["allocator_cap_bytes"],
            "Checkpoint score timing, identity, or roster differs")
    common_shape=None
    for metric_cell in record["by_mode"].values():
        require(len(metric_cell)==cfg["rows"],"LAMBADA complete original split required")
        require(all(set(o)=={"id","target_tokens","context_tokens","word_nll","greedy_word","greedy_tokens"} and
                    o["id"]==i and type(o["target_tokens"]) is int and o["target_tokens"]>0 and
                    type(o["context_tokens"]) is int and o["context_tokens"]>0 and
                    type(o["greedy_tokens"]) is int and 0<=o["greedy_tokens"]<=o["target_tokens"] and
                    o["greedy_word"]==int(o["greedy_tokens"]==o["target_tokens"]) and
                    type(o["word_nll"]) in (float,int) and isfinite(o["word_nll"]) and o["word_nll"]>=0
                    for i,o in enumerate(metric_cell)),"Malformed likelihood output")
        shape=[(x["target_tokens"],x["context_tokens"]) for x in metric_cell]
        if common_shape is None:
            common_shape=shape
        require(shape==common_shape,"Teacher-forcing shape differs across modes")
    require(sum(t for t,_ in common_shape)==source["target_tokens"] and
            sum(c<=32 for _,c in common_shape)==source["input_context_le_32"] and
            Counter(str(t) for t,_ in common_shape)==Counter(source["target_token_histogram"]),
            "Nominal LAMBADA target denominator differs")
    return common_shape


def verify_held(run,known_seal,cfg,source,roster):
    terminal=checked(run/"score-seal.json",known_seal)
    from common import read
    state=read(run/"terminal.json")
    require(state["status"]=="sealed-complete" and state["score_seal_sha256"]==known_seal and
            terminal["model_scoring_complete"] and terminal["study"]==cfg["study"] and
            terminal["runtime"]==cfg["runtime"] and terminal["native_wire_sha256"]==source["held_wire_sha256"] and
            terminal["source_receipt_sha256"]==cfg["source_receipt_sha256"] and
            terminal["plan_sha256"]==digest(HERE/"plan.json") and
            terminal["checkpoint_pins_sha256"]==cfg["historical_selector_pins_sha256"] and
            terminal["held_wire_opened_only_after_preflight"],"Not the admitted complete E170 score seal")
    by_stage=checked(run/"timing-admission.json",terminal["timing_admission_sha256"])
    modes=terminal["admitted_modes"]
    timing=by_stage["joint_projection"] if modes==["full","local"] else by_stage["full_projection"]
    require(modes in (["full"],["full","local"]) and modes==by_stage["modes"] and
            by_stage["go"] and timing["go"] and not by_stage["held_wire_read_before_admission"] and
            timing["projected_all_in_s"]<=cfg["timing"]["max_projected_s"] and
            timing["peak_observed_device_bytes"]<=cfg["timing"]["allocator_cap_bytes"] and
            set(terminal["raw_score_sha256"])==set(by_stage["checkpoints"])==set(roster),
            "Checkpoint fairness/admission differs")
    shape=None
    outputs={}
    for tag,checkpoint in roster.items():
        path=run/f"private-{tag}.json"
        result=checked(path,terminal["raw_score_sha256"][tag])
        require(result["adapter_state_sha256"]==checkpoint["state_sha256"],"Unsealed selected selector state")
        current=validate_summary_record(result,tag,modes,checkpoint["checkpoint_sha256"],source["held_wire_sha256"],source,cfg)
        if shape is None:
            shape=current
        require(shape==current,"Batched target rows differ across selector arms")
        outputs[tag]=result
    return outputs,shape,modes,timing


def previous_base(run,pin,source,cfg,shape):
    seal=checked(run/"score-seal.json",pin["score_seal_sha256"])
    terminal=checked(run/"terminal.json",pin["terminal_sha256"])
    time=checked(run/"timing-admission.json",pin["timing_admission_sha256"])
    tag=pin["tag"]
    require(terminal["status"]=="sealed-complete" and terminal["score_seal_sha256"]==pin["score_seal_sha256"] and
            seal["study"]=="kam-e164-lambada-context-v1" and seal["model_scoring_complete"] and
            seal["held_wire_opened_only_after_preflight"] and seal["full_and_local_equal_fixed_carrier_shape"] and
            seal["native_wire_sha256"]==source["held_wire_sha256"] and
            seal["source_receipt_sha256"]==pin["source_receipt_sha256"]==cfg["source_receipt_sha256"] and
            seal["plan_sha256"]==pin["prior_plan_sha256"] and
            seal["runtime"]==cfg["runtime"] and seal["raw_score_sha256"][tag]==pin["raw_untouched_sha256"] and
            seal["timing_admission_sha256"]==pin["timing_admission_sha256"] and time["go"] and
            pin["legacy_base_loader_declarations_ast_identical"] and
            digest(HERE/"kam_adapter_preservation.py")==pin["legacy_base_registry_sha256"],
            "Untouched reference source, backend, or code differs")
    item=checked(run/f"private-{tag}.json",pin["raw_untouched_sha256"])
    chosen=validate_summary_record(item,tag,["full","local"],None,source["held_wire_sha256"],source,cfg)
    require(shape==chosen,"Untouched baseline must have identical native tuning-free geometry")
    return item


def fractions(data):
    return np.array([[x["greedy_word"],x["word_nll"],x["word_nll"]] for x in data],dtype=float)


def statistic_arrays(outputs,modes):
    panels=[]
    names=[f"{mode}_{k}" for mode in modes for k in BASE_METRICS]
    if "local" in modes:
        names.extend(f"full_minus_local_{k}" for k in BASE_METRICS)
    for seed in SEEDS:
        hard,soft=(outputs[f"{seed}-{arm}"]["by_mode"] for arm in ("top4-linear","soft-linear"))
        cells=[fractions(hard[m])-fractions(soft[m]) for m in modes]
        if "local" in modes:
            cells.append(cells[0]-cells[1])
        panels.append(np.concatenate(cells,axis=1))
    return names,np.stack(panels)


def intervals(names,deltas,components,token_count,settings):
    unique,reverse=np.unique(np.asarray(components),return_inverse=True)
    groups=len(unique)
    sizes=np.bincount(reverse)
    token_sizes=np.bincount(reverse,weights=np.asarray(token_count,dtype=float))
    denom=np.stack([token_sizes if name.endswith("token_nll") else sizes for name in names],axis=-1)
    clustered=np.zeros((3,groups,len(names)),dtype=float)
    for i in range(3):
        np.add.at(clustered[i],reverse,deltas[i])
    effects=clustered.sum(axis=1)/denom.sum(axis=0)
    rng=np.random.default_rng(settings["bootstrap_seed"])
    n=settings["bootstrap_draws"]
    sd=rng.integers(0,3,(n,3))
    bootstrap=np.empty((n,len(names)),dtype=float)
    for lower in range(0,n,48):
        fits=sd[lower:lower+48]
        sample=rng.integers(0,groups,(len(fits),groups))
        num=clustered[fits[:,:,None],sample[:,None,:],:].sum(axis=(1,2))
        bootstrap[lower:lower+len(fits)]=num/(3*denom[sample].sum(axis=1))
    out={}
    for i,name in enumerate(names):
        center=float(effects[:,i].mean())
        bounds=np.quantile(bootstrap[:,i],(.025,.975)).tolist()
        item={"hard_minus_soft":center,"conditional_95":bounds,
              "seed_effects":dict(zip(map(str,SEEDS),effects[:,i].tolist(),strict=True)),
              "favorable_hard_seeds":int((effects[:,i]>0).sum()) if name.endswith("accuracy") else int((effects[:,i]<0).sum()),
              "favorable_soft_seeds":int((effects[:,i]<0).sum()) if name.endswith("accuracy") else int((effects[:,i]>0).sum())}
        if name.endswith("nll") and not name.startswith("full_minus"):
            item["relative_perplexity_hard_over_soft_minus_one"]=expm1(center)
            item["conditional_relative_perplexity_95"]=[expm1(v) for v in bounds]
        out[name]=item
    return out


def gates(comparisons,cfg):
    win=cfg["primary_min_word_accuracy_effect"]
    ppl=cfg["secondary_min_relative_token_perplexity_effect"]
    ds=cfg["required_favorable_seeds"]
    acc=comparisons["full_word_accuracy"]
    loss=comparisons["full_token_nll"]
    return {"numerical_word_accuracy_primary_hard":acc["hard_minus_soft"]>=win and acc["conditional_95"][0]>0 and acc["favorable_hard_seeds"]>=ds,
            "numerical_word_accuracy_primary_soft":acc["hard_minus_soft"]<=-win and acc["conditional_95"][1]<0 and acc["favorable_soft_seeds"]>=ds,
            "token_perplexity_secondary_hard":expm1(loss["hard_minus_soft"])<=-ppl and loss["conditional_95"][1]<0 and loss["favorable_hard_seeds"]>=ds,
            "token_perplexity_secondary_soft":expm1(-loss["hard_minus_soft"])<=-ppl and loss["conditional_95"][0]>0 and loss["favorable_soft_seeds"]>=ds}


def grade(args):
    cfg=plan()
    source=checked(HERE/"source-receipt.json",cfg["source_receipt_sha256"])
    identity=checked(HERE/"selector-pins.json",cfg["historical_selector_pins_sha256"])
    conditions(cfg,source,identity)
    outputs,shape,modes,admission=verify_held(args.run,args.seal,cfg,source,identity["checkpoints"])
    # Group keys and the old descriptive reference join only after all new modes and rows are sealed.
    g=checked(args.groups,source["group_map_sha256"])
    require(set(g)=={str(i) for i in range(cfg["rows"])} and
            all(type(v) in (str,int) for v in g.values()) and len(set(g.values()))==source["groups"],
            "Source grouping changed")
    components=[f"{type(g[str(i)]).__name__}:{g[str(i)]}" for i in range(cfg["rows"])]
    base=previous_base(args.base,identity["untouched_e164_reuse"],source,cfg,shape)
    strata={"all":list(range(len(shape))),
            "single_target_token":[i for i,(t,_) in enumerate(shape) if t==1],
            "multiple_target_tokens":[i for i,(t,_) in enumerate(shape) if t>1]}
    def metrics(record):
        return {m:{s:summarize(record["by_mode"][m],i) for s,i in strata.items()} for m in modes}
    by_policy={tag:metrics(row) for tag,row in outputs.items()}
    means={}
    for arm in ("soft-linear","top4-linear"):
        current={}
        for mode in modes:
            item={m:fsum(by_policy[f"{seed}-{arm}"][mode]["all"][m] for seed in SEEDS)/3
                  for m in ("greedy_word_accuracy","target_token_accuracy","word_nll","token_nll")}
            item.update(word_perplexity=exp(item["word_nll"]),token_perplexity=exp(item["token_nll"]))
            current[mode]=item
        means[arm]=current
    names,delta=statistic_arrays(outputs,modes)
    comparisons=intervals(names,delta,components,[t for t,_ in shape],cfg["stats"])
    report={"study":cfg["study"],"score_seal_sha256":args.seal,"checkpoint_step":1024,
            "rows":cfg["rows"],"target_tokens":source["target_tokens"],"groups":source["groups"],
            "mode_scope":modes,"bootstrap":cfg["stats"],"checkpoint_metrics":by_policy,"paired_policy_means":means,
            "matched_top4_minus_soft":comparisons,"decisions":gates(comparisons,cfg),
            "descriptive_e164_untouched_reused":metrics(base),
            "e164_untouched_reference_sha256":identity["untouched_e164_reuse"]["raw_untouched_sha256"],
            "pg19_lambada_or_pretraining_overlap_known":False,
            "selector_eager_dense_attention_latency_scope_not_production_sparse":True,
            "projected_all_in_s":admission["projected_all_in_s"],
            "new_device_seconds_by_checkpoint_mode":{k:v["seconds_by_mode"] for k,v in outputs.items()},
            "aggregate_only":True}
    print("E170 aggregate-only SHA-256",write(args.output,report))


def fixture():
    cfg=plan()
    a=np.tile([[[1,-1,-1],[0,-2,-2]]],(3,1,1))
    names=list(f"full_{m}" for m in BASE_METRICS)
    r=intervals(names,a,["single","single"],[1,2],{"bootstrap_draws":128,"bootstrap_seed":23})
    require(r["full_word_accuracy"]["conditional_95"]==[.5,.5] and
            r["full_word_nll"]["conditional_95"]==[-1.5,-1.5] and
            r["full_token_nll"]["conditional_95"]==[-1.,-1.] and
            gates(r,cfg)["numerical_word_accuracy_primary_hard"],
            "Independent metric normalization or exact draw fails")
    print("Generated E170 paired scoring fixture passed.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for k in ("run","base","groups","output"):
        parser.add_argument("--"+k,type=Path)
    parser.add_argument("--seal")
    parser.add_argument("--fixture",action="store_true")
    args=parser.parse_args()
    fixture() if args.fixture else grade(args)

"""Count-only exact LAMBADA metrics from all seven sealed fixed likelihood runs."""
from argparse import ArgumentParser
from collections import Counter
from math import exp, fsum, isfinite
from pathlib import Path

import numpy as np

from common import HERE, checked, digest, key, plan, read, require, write


NAMES=("full_word_accuracy","full_word_nll","full_token_nll","full_minus_local_word_accuracy",
       "local_minus_full_word_nll","local_minus_full_token_nll")


def authenticated(run,source,cfg,requested):
    terminal=read(run/"terminal.json")
    require(terminal["status"]=="sealed-complete" and terminal["score_seal_sha256"]==requested,
            "Incomplete held run is outside exact evaluation")
    seal=checked(run/"score-seal.json",requested)
    require(seal["study"]==cfg["study"] and seal["model_scoring_complete"] and
            seal["native_wire_sha256"]==source["held_wire_sha256"] and
            seal["source_receipt_sha256"]==cfg["source_receipt_sha256"] and
            seal["plan_sha256"]==digest(HERE/"plan.json") and
            seal["held_wire_opened_only_after_preflight"] and
            seal["full_and_local_equal_fixed_carrier_shape"] and seal["runtime"]==cfg["runtime"],
            "Registered stage/source/result seal changed")
    admission=checked(run/"timing-admission.json",seal["timing_admission_sha256"])
    tags=[key(t) for t in cfg["checkpoints"]]
    require(admission["go"] and admission["held_wire_read_before_admission"] is False and
            admission["projected_all_in_s"]<=cfg["timing"]["max_projected_s"] and
            admission["peak_observed_device_bytes"]<=cfg["timing"]["allocator_cap_bytes"] and
            set(tags)==set(admission["checkpoints"])==set(seal["raw_score_sha256"]),
            "All seven matching checkpoints must have passed generated admission")
    outputs={}
    shape=None
    pins=read(HERE/"checkpoints.json")["models"]
    expected_batches=sum((r["rows"]+cfg["batch"]-1)//cfg["batch"] for r in source["width_buckets"])
    for tag in tags:
        row=checked(run/f"private-{tag}.json",seal["raw_score_sha256"][tag])
        require(row["checkpoint"]==tag and row["adapter_sha256"]==pins[tag]["adapter_sha256"] and
                row["held_wire_sha256"]==seal["native_wire_sha256"] and set(row["by_mode"])=={"full","local"} and
                row["batches_by_mode"]=={"full":expected_batches,"local":expected_batches} and
                set(row["seconds_by_mode"])=={"full","local"} and all(isfinite(v) and v>0 for v in row["seconds_by_mode"].values()) and
                max(row["peak"].values())<=cfg["timing"]["allocator_cap_bytes"],
                "Checkpoint token roster or assignment identity changed")
        for mode in ("full","local"):
            rows=row["by_mode"][mode]
            require(len(rows)==cfg["rows"],"Official denominator changed")
            require(all(set(o)=={"id","target_tokens","context_tokens","word_nll","greedy_word","greedy_tokens"} and
                        o["id"]==i and type(o["target_tokens"]) is int and o["target_tokens"]>0 and
                        type(o["context_tokens"]) is int and o["context_tokens"]>0 and
                        type(o["greedy_tokens"]) is int and 0<=o["greedy_tokens"]<=o["target_tokens"] and
                        o["greedy_word"]==int(o["greedy_tokens"]==o["target_tokens"]) and
                        type(o["word_nll"]) in (float,int) and isfinite(o["word_nll"]) and o["word_nll"]>=0
                        for i,o in enumerate(rows)),"Invalid word-level likelihood or greedy outcomes")
            here=[(o["target_tokens"],o["context_tokens"]) for o in rows]
            if shape is None:
                shape=here
            require(shape==here,"Target lengths or context lengths changed across conditions")
        outputs[tag]=row
    require(sum(t for t,c in shape)==source["target_tokens"] and
            sum(c<=32 for t,c in shape)==source["input_context_le_32"] and
            Counter(str(t) for t,c in shape)==Counter(source["target_token_histogram"]),
            "Sealed target/cutoff denominator differs from the prefigured source ledger")
    return outputs,shape,admission


def summarize(rows,positions):
    if not positions:
        return {"rows":0,"target_tokens":0,"status":"empty_in_registered_source"}
    active=[rows[i] for i in positions]
    n=len(active)
    t=sum(x["target_tokens"] for x in active)
    ln=fsum(x["word_nll"] for x in active)
    exact=sum(x["greedy_word"] for x in active)
    greedy_tokens=sum(x["greedy_tokens"] for x in active)
    return {"rows":n,"target_tokens":t,"greedy_word_exact":exact,"greedy_word_accuracy":exact/n,
            "greedy_target_tokens":greedy_tokens,"target_token_accuracy":greedy_tokens/t,
            "word_nll":ln/n,"token_nll":ln/t,"word_perplexity":exp(ln/n),"token_perplexity":exp(ln/t)}


def switched_vectors(source):
    full,local=(source["by_mode"][m] for m in ("full","local"))
    hit_f=np.array([o["greedy_word"] for o in full],dtype=float)
    nll_f=np.array([o["word_nll"] for o in full],dtype=float)
    hit_l=np.array([o["greedy_word"] for o in local],dtype=float)
    nll_l=np.array([o["word_nll"] for o in local],dtype=float)
    return np.stack((hit_f,nll_f,nll_f,hit_f-hit_l,nll_l-nll_f,nll_l-nll_f),axis=1)


def bootstrap(delta,components,token_count,cfg):
    shape,reverse=np.unique(np.asarray(components),return_inverse=True)
    groups=len(shape)
    ng=np.bincount(reverse)
    tg=np.bincount(reverse,weights=np.asarray(token_count,dtype=float))
    denom=np.stack((ng,ng,tg,ng,ng,tg),axis=1)
    summary=np.zeros((3,groups,len(NAMES)),dtype=float)
    for i in range(3):
        np.add.at(summary[i],reverse,delta[i])
    totals=denom.sum(0)
    effects=summary.sum(1)/totals[None,:]
    drawing=np.random.default_rng(cfg["bootstrap_seed"])
    ns=cfg["bootstrap_draws"]
    seeds=drawing.integers(0,3,(ns,3))
    uncertainty=np.empty((ns,len(NAMES)),dtype=float)
    # Process in compact blocks so 5,151 component rows stay bounded in RAM.
    for at in range(0,ns,64):
        part=seeds[at:at+64]
        groups_ix=drawing.integers(0,groups,(len(part),groups))
        sample=summary[part[:,:,None],groups_ix[:,None,:],:].sum((1,2))
        uncertainty[at:at+len(part)]=sample/(denom[groups_ix].sum(1)*3)
    return effects,uncertainty


def assertions(effects,uncertainty,fit_seeds):
    result={}
    for i,k in enumerate(NAMES):
        point=float(effects[:,i].mean())
        left,right=np.quantile(uncertainty[:,i],(.025,.975))
        result[k]={"kam_minus_dot":point,"conditional_95":[float(left),float(right)],
                   "dot_minus_kam":-point,"opposite_conditional_95":[float(-right),float(-left)],
                   "per_seed_kam_minus_dot":{str(s):float(v) for s,v in zip(fit_seeds,effects[:,i],strict=True)},
                   "positive_seeds":int((effects[:,i]>0).sum()),"negative_seeds":int((effects[:,i]<0).sum())}
    return result


def decisions(comparisons,base):
    primary=comparisons["full_word_accuracy"]
    ctx=comparisons["full_minus_local_word_accuracy"]
    allowed=base>=.25
    kam=(primary["kam_minus_dot"]>=.02 and primary["conditional_95"][0]>0 and
         primary["positive_seeds"]>=2)
    dot=(primary["dot_minus_kam"]>=.02 and primary["opposite_conditional_95"][0]>0 and
         primary["negative_seeds"]>=2)
    return {"untouched_full_competence_ge_25pct":allowed,"positive_architecture_gate":kam,
            "opposite_architecture_gate":dot,"positive_context_gate":
            ctx["kam_minus_dot"]>0 and ctx["conditional_95"][0]>0,
            "opposite_context_gate":ctx["dot_minus_kam"]>0 and ctx["opposite_conditional_95"][0]>0,
            "context_specific_architecture_interpretation":allowed and kam and
            ctx["kam_minus_dot"]>0 and ctx["conditional_95"][0]>0}


def main(args):
    cfg=plan()
    source=checked(args.source_receipt,cfg["source_receipt_sha256"])
    outputs,shape,admission=authenticated(args.run,source,cfg,args.expected_score_seal)
    # An independently stored source-group mapping is read only after scoring is sealed.
    groups=checked(args.groups,source["group_map_sha256"])
    require(set(groups)=={str(i) for i in range(cfg["rows"])} and
            all(type(v) in (str,int) for v in groups.values()) and len(set(groups.values()))==source["groups"],
            "Duplicate-text grouping no longer matches the original source")
    components=[f"{type(groups[str(i)]).__name__}:{groups[str(i)]}" for i in range(cfg["rows"])]
    require(len(set(components))==source["groups"],"Component normalization merged different identities")
    ids={"all":list(range(cfg["rows"])),
         "single_target_token":[i for i,(t,c) in enumerate(shape) if t==1],
         "multiple_target_tokens":[i for i,(t,c) in enumerate(shape) if t>1],
         "context_32_or_fewer":[i for i,(t,c) in enumerate(shape) if c<=32],
         "context_longer_than_32":[i for i,(t,c) in enumerate(shape) if c>32]}
    metrics={}
    for tag,result in outputs.items():
        metrics[tag]={"by_mode":{mode:{names:summarize(rows,a) for names,a in ids.items()}
                                 for mode,rows in result["by_mode"].items()},
                      "seconds_by_mode":result["seconds_by_mode"],"batches_by_mode":result["batches_by_mode"],
                      "device_peak":result["peak"]}
    seeds=sorted({r[0] for r in cfg["checkpoints"] if r[0]})
    deltas=np.stack([switched_vectors(outputs[f"{s}-lower_lr_kl05-kam"])-
                     switched_vectors(outputs[f"{s}-lower_lr_kl05-dot"]) for s in seeds])
    eff,draw=bootstrap(deltas,components,[t for t,c in shape],cfg["stats"])
    compared=assertions(eff,draw,seeds)
    base=metrics["0-untouched-pretrained"]["by_mode"]["full"]["all"]["greedy_word_accuracy"]
    triplets={}
    for variant in ("kam","dot"):
        triplets[variant]={m:{
            metric:fsum(metrics[f"{s}-lower_lr_kl05-{variant}"]["by_mode"][m]["all"][metric] for s in seeds)/len(seeds)
            for metric in ("greedy_word_accuracy","word_nll","token_nll")}
            for m in ("full","local")}
        for mode in ("full","local"):
            u=triplets[variant][mode]
            u.update(word_perplexity=exp(u["word_nll"]),token_perplexity=exp(u["token_nll"]))
    report={"study":cfg["study"],"source_receipt_sha256":cfg["source_receipt_sha256"],
            "score_seal_sha256":args.expected_score_seal,"rows":cfg["rows"],"target_tokens":source["target_tokens"],
            "exact_normalized_duplicate_groups":source["groups"],"book_identifiers_verified":False,
            "bootstrap":cfg["stats"],"checkpoint_scores":metrics,"paired_seed_arm_means":triplets,
            "paired_fixed_scope_contrasts":compared,
            "gate":decisions(compared,base),
            "projection_receipt":{"projected_all_in_s":admission["projected_all_in_s"],
                                  "maximum_device_bytes":admission["peak_observed_device_bytes"]},
            "all_context_scores_on_exact_same_original_tokens":True,
            "contains_no_row_level_ids_or_values":True}
    print("E164 count-only score SHA-256",write(args.output,report))


def fixture():
    tiny={"checkpoint":"generated","by_mode":{"full":[
        {"id":0,"target_tokens":1,"word_nll":1.,"greedy_word":1,"greedy_tokens":1},
        {"id":1,"target_tokens":2,"word_nll":2.,"greedy_word":0,"greedy_tokens":1}],
        "local":[{"id":0,"target_tokens":1,"word_nll":3.,"greedy_word":0,"greedy_tokens":0},
        {"id":1,"target_tokens":2,"word_nll":1.,"greedy_word":1,"greedy_tokens":2}]}}
    one=summarize(tiny["by_mode"]["full"],[0,1])
    require(one["word_nll"]==1.5 and one["token_nll"]==1.0 and one["word_perplexity"]==exp(1.5)
            and one["greedy_word_accuracy"]==.5 and summarize([],[])["rows"]==0,"Exact likelihood denominators differ")
    arr=np.stack([switched_vectors(tiny)]*3)
    e,d=bootstrap(arr,["same","same"],[1,2],{"bootstrap_draws":128,"bootstrap_seed":4})
    a=assertions(e,d,[1,2,3])
    require(a["full_word_nll"]["conditional_95"]==[1.5,1.5] and
            a["full_token_nll"]["conditional_95"]==[1.,1.] and
            a["local_minus_full_word_nll"]["conditional_95"]==[.5,.5],"Duplicate grouping or token normalization differs")
    print("Generated LAMBADA conditioned likelihood and independent denominators fixture passed.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("run","source-receipt","groups","output"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--expected-score-seal")
    p.add_argument("--fixture",action="store_true")
    a=p.parse_args()
    fixture() if a.fixture else main(a)

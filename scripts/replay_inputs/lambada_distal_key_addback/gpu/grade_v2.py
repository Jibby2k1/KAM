"""E177 role unblinding and prespecified add-back gates after all seven seals."""
from argparse import ArgumentParser
from collections import Counter
from math import exp, fsum, isfinite
from pathlib import Path

import numpy as np

from common import HERE, checked, digest, key, plan, read, require, write
from distal_geometry import MODES
from grade_local import summarize
from runner import setup_inputs

SEEDS=(731201,731211,731221)
REFERENCE="0-untouched-pretrained"
ARM_KEYS=("full","local","target","sham")
DELTA_KEYS=(("local_minus_full","local","full"),("local_minus_target","local","target"),
            ("sham_minus_target","sham","target"),("local_minus_sham","local","sham"),
            ("target_minus_full","target","full"))
METRICS=("word_accuracy","word_nll","token_nll")


def records(run,seal_sha,cfg,source,models):
    terminal=read(run/"terminal.json")
    require(terminal["status"]=="sealed-complete" and terminal["score_seal_sha256"]==seal_sha and
            terminal["held_wire_opened"],"No sealed complete E177 checkpoint run")
    seal=checked(run/"score-seal.json",seal_sha)
    require(seal["study"]==cfg["study"] and seal["model_scoring_complete"] and seal["modes"]==list(MODES)
            and seal["held_wire_opened_only_after_preflight"] and seal["private_roles_unavailable_during_scoring"]
            and seal["native_wire_sha256"]==source["held_wire_sha256"] and seal["runtime"]==cfg["runtime"]
            and seal["source_receipt_sha256"]==cfg["source_receipt_sha256"] and
            seal["plan_sha256"]==digest(HERE/"plan.json"),"Sealed checkpoint or source scope changed")
    admit=checked(run/"timing-admission.json",seal["timing_admission_sha256"])
    ordered=[key(x) for x in cfg["checkpoints"]]
    require(admit["go"] and admit["modes"]==list(MODES) and
            not admit["held_wire_read_before_admission"] and not admit["private_role_map_available"] and
            admit["projected_all_in_s"]<=cfg["timing"]["max_projected_s"] and
            admit["peak_observed_device_bytes"]<=cfg["timing"]["allocator_cap_bytes"] and
            set(ordered)==set(seal["raw_score_sha256"])==set(admit["checkpoints"]),
            "Whole-panel admission gate not authenticated")
    for m in admit["checkpoints"].values():
        g=m["generated"]
        require(g["all_branches_finite"] and g["scalar_key_mask_and_target_geometry"] and
                set(g["branches"])==set(MODES) and all(
                g["branches"][a]["exact_mutation_invariance"] and g["branches"][a]["unmasked_visible_positive"]
                for a in MODES[1:]) and all(g["branches"][a]["restored_key_positive_and_local_bit_exact"]
                for a in MODES[2:]),"Add-back correctness gate missing")
    count=sum((s["rows"]+cfg["batch"]-1)//cfg["batch"] for s in source["width_buckets"])
    outputs={}
    shape=None
    for tag in ordered:
        x=checked(run/f"private-{tag}.json",seal["raw_score_sha256"][tag])
        require(x["checkpoint"]==tag and x["held_wire_sha256"]==source["held_wire_sha256"] and
                x["adapter_sha256"]==models[tag]["adapter_sha256"] and set(x["by_mode"])==set(MODES) and
                set(x["seconds_by_mode"])==set(MODES) and all(isfinite(t) and t>0 for t in x["seconds_by_mode"].values())
                and x["batches_by_mode"]=={m:count for m in MODES}
                and max(x["peak"].values())<=cfg["timing"]["allocator_cap_bytes"],
                "Sealed model assignment, timing, or matched shape differs")
        for arm in MODES:
            rows=x["by_mode"][arm]
            require(len(rows)==cfg["rows"] and all(
                set(r)=={"context_tokens","target_tokens","word_nll","greedy_word","greedy_tokens","id"} and
                r["id"]==i and type(r["target_tokens"]) is int and r["target_tokens"]>0 and
                type(r["context_tokens"]) is int and r["context_tokens"]>32 and
                type(r["greedy_tokens"]) is int and 0<=r["greedy_tokens"]<=r["target_tokens"] and
                r["greedy_word"]==int(r["greedy_tokens"]==r["target_tokens"]) and
                type(r["word_nll"]) in (float,int) and isfinite(r["word_nll"]) and r["word_nll"]>=0
                for i,r in enumerate(rows)),"Incomplete or malformed word likelihoods")
            here=[(r["context_tokens"],r["target_tokens"]) for r in rows]
            if shape is None:
                shape=here
            require(shape==here,"Causal branch received different source teacher-forcing lengths")
        outputs[tag]=x
    require(sum(t for _,t in shape)==source["target_tokens"] and
            Counter(str(t) for _,t in shape)==Counter(source["target_token_histogram"]),
            "Published source target denominator changed")
    return outputs,shape,admit


def unblind(modes,truth):
    target=[]
    sham=[]
    n=len(modes["full"])
    for i in range(n):
        membership=truth[str(i)]["target_mode"]
        negative="keep_b" if membership=="keep_a" else "keep_a"
        target.append(modes[membership][i])
        sham.append(modes[negative][i])
    return {"full":modes["full"],"local":modes["local"],"target":target,"sham":sham}


def sort_roles(truth,source):
    require(set(truth)=={str(i) for i in range(source["rows"])} and all(
        set(x)=={"group","target_mode"} and type(x["group"]) is int and x["target_mode"] in MODES[2:]
        for x in truth.values()),"Invalid blinded role/component sidecar")
    components=[truth[str(i)]["group"] for i in range(source["rows"])]
    require(len(set(components))==source["groups"]==source["rows"],"Source group floor or uniqueness changed")
    return components


def vectors(rows):
    arrays={
        mode:np.array([[x["greedy_word"],x["word_nll"],x["word_nll"]] for x in rows[mode]],dtype=float)
        for mode in ARM_KEYS
    }
    return np.concatenate([arrays[a]-arrays[b] for _,a,b in DELTA_KEYS],axis=1)


def bootstrap(tables,groups,target_counts,stat_cfg,cross,include_ratio=True):
    fit_count,n,width=tables.shape
    require(len(groups)==len(target_counts)==n and width==len(DELTA_KEYS)*len(METRICS) and
            fit_count==(3 if cross else 1),
            "Incorrect grouped paired bootstrap dimensions")
    roster,reverse=np.unique(np.asarray(groups),return_inverse=True)
    n_groups=len(roster)
    counts=np.bincount(reverse)
    weights=np.bincount(reverse,weights=np.asarray(target_counts,dtype=float))
    denom=np.tile(np.stack([counts,counts,weights],axis=1),(1,len(DELTA_KEYS)))
    total=np.zeros((fit_count,n_groups,width))
    for i in range(fit_count):
        np.add.at(total[i],reverse,tables[i])
    point=total.sum(1)/denom.sum(0)
    rng=np.random.default_rng(stat_cfg["bootstrap_seed"])
    draws=stat_cfg["bootstrap_draws"]
    fit_ids=rng.integers(0,fit_count,(draws,fit_count))
    values=np.empty((draws,width))
    for index in range(0,draws,64):
        seeds=fit_ids[index:index+64]
        selected=rng.integers(0,n_groups,(len(seeds),n_groups))
        numerator=total[seeds[:,:,None],selected[:,None,:],:].sum(axis=(1,2))
        values[index:index+len(seeds)]=numerator/(fit_count*denom[selected].sum(axis=1))
    out={}
    names=[f"{contrast}_{metric}" for contrast,_,_ in DELTA_KEYS for metric in METRICS]
    for i,k in enumerate(names):
        out[k]={"effect":float(point[:,i].mean()),
                "conditional_95":np.quantile(values[:,i],(.025,.975)).tolist()}
        if cross:
            out[k].update(per_seed=dict(zip(map(str,SEEDS),point[:,i].tolist(),strict=True)),
                          positive_seeds=int((point[:,i]>0).sum()),negative_seeds=int((point[:,i]<0).sum()))
    if include_ratio:
        denominator=names.index("local_minus_full_word_nll")
        nonpositive=int((values[:,denominator]<=0).sum())
        point_denominator=float(point[:,denominator].mean())
        valid=not nonpositive and point_denominator>0
        for label,operation in (("word_nll_recovered_fraction","local_minus_target_word_nll"),
                                ("word_nll_sham_recovered_fraction","local_minus_sham_word_nll")):
            numerator=names.index(operation)
            ratio=float(point[:,numerator].mean()/point_denominator) if valid else None
            interval=np.quantile(values[:,numerator]/values[:,denominator],(.025,.975)).tolist() if valid else None
            observed=float(point[:,numerator].mean()/point_denominator) if point_denominator!=0 else None
            out[label]={"effect":ratio,"conditional_95":interval,"unclipped_observed_fraction":observed,
                        "nonpositive_bootstrap_denominators":nonpositive}
    return out


def decisions(base,base_full,cfg):
    threshold=cfg["decision"]
    competent=base_full>=threshold["minimum_untouched_full_accuracy"]
    checks={"untouched_competence":competent}
    for decision,metric in (("long_context_gap","local_minus_full_word_nll"),
                            ("target_gain","local_minus_target_word_nll"),
                            ("target_specificity","sham_minus_target_word_nll"),
                            ("recovered_fraction","word_nll_recovered_fraction")):
        x=base[metric]
        checks[decision]=bool(x["effect"] is not None and x["effect"]>=threshold[decision] and
                              x["conditional_95"][0]>0)
    checks["distal_addback_passes"]=all(checks.values())
    return checks


def main(args):
    cfg=plan()
    source,_,pins=setup_inputs(cfg)
    every,shapes,admit=records(args.run,args.seal,cfg,source,pins)
    sidecar=checked(args.roles,source["group_map_sha256"])
    groups=sort_roles(sidecar,source)
    typed={tag:unblind(rec["by_mode"],sidecar) for tag,rec in every.items()}
    separate={"all":list(range(len(shapes))),
              "single_target_subtoken":[i for i,(_,t) in enumerate(shapes) if t==1],
              "multiple_target_subtokens":[i for i,(_,t) in enumerate(shapes) if t>1]}
    absolute={tag:{mode:{s:summarize(rows,indices) for s,indices in separate.items()}
                   for mode,rows in rec.items()} for tag,rec in typed.items()}
    targets=[t for _,t in shapes]
    stat=cfg["stats"]
    control=bootstrap(vectors(typed[REFERENCE])[None,:,:],groups,targets,stat,False)
    by_policy={arm:np.stack([vectors(typed[f"{seed}-lower_lr_kl05-{arm}"]) for seed in SEEDS]) for arm in ("kam","dot")}
    sensitivity={arm:bootstrap(table,groups,targets,stat,True) for arm,table in by_policy.items()}
    interaction=bootstrap(by_policy["kam"]-by_policy["dot"],groups,targets,stat,True,False)
    pooled={}
    for arm in ("kam","dot"):
        pooled[arm]={}
        for mode in ARM_KEYS:
            m={field:fsum(absolute[f"{seed}-lower_lr_kl05-{arm}"][mode]["all"][field] for seed in SEEDS)/3
               for field in ("greedy_word_accuracy","target_token_accuracy","word_nll","token_nll")}
            m.update(word_perplexity=exp(m["word_nll"]),token_perplexity=exp(m["token_nll"]))
            pooled[arm][mode]=m
    base_full=absolute[REFERENCE]["full"]["all"]["greedy_word_accuracy"]
    out={"study":cfg["study"],"score_seal_sha256":args.seal,"source_receipt_sha256":cfg["source_receipt_sha256"],
         "rows":source["rows"],"target_tokens":source["target_tokens"],"groups":source["groups"],
         "input_source_e164_overlap_exact_normalized_count":0,"author_and_book_dependencies_unverified":True,
         "input_source_e171_overlap_exact_normalized_count":0,
         "four_arms_share_original_position_tokens_targets":True,"semantically_null_sham_not_established":True,
         "scores_per_checkpoint_arm":absolute,"paired_seed_means":pooled,
         "untouched_within_source_distal_effects":control,"adapter_within_policy_distal_effects":sensitivity,
         "kam_minus_dot_interaction":interaction,"bootstrap":stat,
         "prespecified_decisions":decisions(control,base_full,cfg),
         "synchronized_seconds_by_checkpoint_blind_arm":{tag:r["seconds_by_mode"] for tag,r in every.items()},
         "admitted_peak_bytes":admit["peak_observed_device_bytes"],"aggregate_only":True,
         "grader_sha256":digest(Path(__file__))}
    print("E177 aggregate-only receipt SHA-256",write(args.output,out))


def fixture(cfg):
    synthetic={"full":[{"greedy_word":1,"word_nll":1.},{"greedy_word":1,"word_nll":2.}],
               "local":[{"greedy_word":0,"word_nll":4.},{"greedy_word":0,"word_nll":6.}],
               "keep_a":[{"greedy_word":1,"word_nll":2.},{"greedy_word":0,"word_nll":5.}],
               "keep_b":[{"greedy_word":0,"word_nll":3.},{"greedy_word":1,"word_nll":3.}]}
    private_roles={"0":{"group":0,"target_mode":"keep_a"},"1":{"group":1,"target_mode":"keep_b"}}
    components=sort_roles(private_roles,{"groups":2,"rows":2})
    unblinded=unblind(synthetic,private_roles)
    table=vectors(unblinded)
    cfg_stats={"bootstrap_seed":7,"bootstrap_draws":256}
    ctl=bootstrap(table[None,:,:],components,[1,2],cfg_stats,False)
    effect=bootstrap(np.stack([table*.5]*3),components,[1,2],cfg_stats,True)
    require(ctl["sham_minus_target_word_nll"]["effect"]==1.5 and
            ctl["sham_minus_target_token_nll"]["effect"]==1. and
            ctl["sham_minus_target_word_accuracy"]["effect"]==-1 and
            ctl["word_nll_recovered_fraction"]["effect"]==5/7 and
            ctl["word_nll_sham_recovered_fraction"]["effect"]==2/7 and
            ctl["target_minus_full_word_nll"]["effect"]==1. and
            effect["sham_minus_target_word_nll"]["conditional_95"]==[.5,1.] and
            decisions(ctl,1.,cfg)["distal_addback_passes"] and
            bootstrap(-table[None,:,:],components,[1,2],cfg_stats,False)["word_nll_recovered_fraction"]["effect"] is None,
            "Generated blinded role signs, token denominators or gate changed")
    return True


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("run","roles","output"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--seal")
    p.add_argument("--fixture",action="store_true")
    args=p.parse_args()
    if args.fixture:
        fixture(plan())
        print("E177 generated role signs, ratios and denominators passed.")
    else:
        main(args)

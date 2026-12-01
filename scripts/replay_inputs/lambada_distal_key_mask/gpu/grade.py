"""E171 role-unblinding only after all seven checkpoints' output seals."""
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
ARM_KEYS=("full","target_mask","sham_mask")
DELTA_KEYS=(("target_minus_sham","target_mask","sham_mask"),("target_minus_full","target_mask","full"),
            ("sham_minus_full","sham_mask","full"))
METRICS=("word_accuracy","word_nll","token_nll")


def records(run,seal_sha,cfg,source,models):
    terminal=read(run/"terminal.json")
    require(terminal["status"]=="sealed-complete" and terminal["score_seal_sha256"]==seal_sha and
            terminal["held_wire_opened"],"No sealed complete E171 checkpoint run")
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
                for a in MODES[1:]),"Noncontiguous mask correctness gate missing")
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
        negative="mask_b" if membership=="mask_a" else "mask_a"
        target.append(modes[membership][i])
        sham.append(modes[negative][i])
    return {"full":modes["full"],"target_mask":target,"sham_mask":sham}


def sort_roles(truth,source):
    require(set(truth)=={str(i) for i in range(source["rows"])} and all(
        set(x)=={"group","target_mode"} and type(x["group"]) is int and x["target_mode"] in MODES[1:]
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


def bootstrap(tables,groups,target_counts,stat_cfg,cross):
    fit_count,n,width=tables.shape
    require(len(groups)==len(target_counts)==n and width==9 and fit_count==(3 if cross else 1),
            "Incorrect grouped paired bootstrap dimensions")
    roster,reverse=np.unique(np.asarray(groups),return_inverse=True)
    n_groups=len(roster)
    counts=np.bincount(reverse)
    weights=np.bincount(reverse,weights=np.asarray(target_counts,dtype=float))
    denom=np.tile(np.stack([counts,counts,weights],axis=1),(1,3))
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
    return out


def decisions(base,interaction,base_full,cfg):
    acc=base["target_minus_sham_word_accuracy"]
    nll=base["target_minus_sham_word_nll"]
    secondary=interaction["target_minus_sham_word_nll"]
    threshold=cfg["decision"]
    competent=base_full>=threshold["minimum_untouched_full_accuracy"]
    return {"untouched_competence":competent,
            "untouched_meaningful_distal_access":competent and
              nll["effect"]>=threshold["primary_word_nll_nats"] and nll["conditional_95"][0]>0 and acc["effect"]<=0,
            "kam_larger_distal_sensitivity":secondary["effect"]>=threshold["interaction_word_nll_nats"] and
              secondary["conditional_95"][0]>0 and secondary["positive_seeds"]>=threshold["interaction_favorable_seeds"],
            "dot_larger_distal_sensitivity":secondary["effect"]<=-threshold["interaction_word_nll_nats"] and
              secondary["conditional_95"][1]<0 and secondary["negative_seeds"]>=threshold["interaction_favorable_seeds"]}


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
    interaction=bootstrap(by_policy["kam"]-by_policy["dot"],groups,targets,stat,True)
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
         "three_arms_share_original_position_tokens_targets":True,"semantically_null_sham_not_established":True,
         "scores_per_checkpoint_arm":absolute,"paired_seed_means":pooled,
         "untouched_within_source_distal_effects":control,"adapter_within_policy_distal_effects":sensitivity,
         "kam_minus_dot_interaction":interaction,"bootstrap":stat,
         "prespecified_decisions":decisions(control,interaction,base_full,cfg),
         "synchronized_seconds_by_checkpoint_blind_arm":{tag:r["seconds_by_mode"] for tag,r in every.items()},
         "admitted_peak_bytes":admit["peak_observed_device_bytes"],"aggregate_only":True}
    print("E171 aggregate-only receipt SHA-256",write(args.output,out))


def fixture(cfg):
    synthetic={"full":[{"greedy_word":1,"word_nll":1.},{"greedy_word":1,"word_nll":2.}],
               "mask_a":[{"greedy_word":0,"word_nll":2.},{"greedy_word":1,"word_nll":2.}],
               "mask_b":[{"greedy_word":1,"word_nll":1.},{"greedy_word":0,"word_nll":4.}]}
    private_roles={"0":{"group":0,"target_mode":"mask_a"},"1":{"group":1,"target_mode":"mask_b"}}
    components=sort_roles(private_roles,{"groups":2,"rows":2})
    unblinded=unblind(synthetic,private_roles)
    table=vectors(unblinded)
    cfg_stats={"bootstrap_seed":7,"bootstrap_draws":256}
    ctl=bootstrap(table[None,:,:],components,[1,2],cfg_stats,False)
    effect=bootstrap(np.stack([table*.5]*3),components,[1,2],cfg_stats,True)
    require(ctl["target_minus_sham_word_nll"]["effect"]==1.5 and
            ctl["target_minus_sham_token_nll"]["effect"]==1. and
            ctl["target_minus_sham_word_accuracy"]["effect"]==-1 and
            effect["target_minus_sham_word_nll"]["conditional_95"]==[.5,1.] and
            decisions(ctl,effect,1.,cfg)["untouched_meaningful_distal_access"],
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
        print("E171 independent generated score signs and denominators passed.")
    else:
        main(args)

"""Owner-only exact per-cell grade and crossed seed × component decision."""
from hashlib import sha256

import numpy as np

from final_score_e377 import ANSWERS, HYPER, RANKS, canonical_groups
from final_source_e377 import GLOSS, LITERAL, ROLES
from probe_e377 import STRICT_MARGIN, choose, nll_numpy, target_classes
from source_e377 import LAYOUT, require

DRAWS=8192
RESAMPLE_SEED=377271
MODEL_N=5
FAMILY_N=4
COMPONENT_N=12


def names_expected():
    return ({f"rank/{role}/{name}" for role in ROLES for name in RANKS}
            |{f"hybrid/{axis}/{name}" for axis in ("key","query") for name in HYPER}
            |{f"collision/{i}" for i in (0,1)}
            |{f"answers/{name}" for name in ANSWERS[:3]})


def complete(mask):
    return mask.reshape(len(mask),-1).all(axis=-1)


def exactly_scored(a,base,shape):
    require(a.shape==(*base,*shape) and a.dtype==np.float64 and np.isfinite(a).all(),
            "E377F_nonfinite_or_wrong_fixed_score_shape")


def group_vec(values):
    require(values.size and values.shape[0]%COMPONENT_N==0 and np.isfinite(values).all(),
            "E377F_missing_component_or_shape_for_group_grade")
    return values.reshape(COMPONENT_N,-1).mean(axis=-1)


def add(table,prefix,metrics):
    for m,a in metrics.items():
        table[f"{prefix}/{m}"]=group_vec(a)


def metrics_rank(scores,gold):
    choice,margin=choose(scores)
    selected=np.take_along_axis(scores,gold[...,None],axis=-1)[...,0]
    rank=((selected[...,None]-scores)<=STRICT_MARGIN).sum(axis=-1)
    match=choice==gold
    out={"strict_top1":match,"strict_complete":complete(match),"strict_abstain":choice<0,
         "raw_exact_tie":margin==0,"mean_strict_rank":rank,"address_nll":nll_numpy(scores,gold)}
    for q in range(2):
        for w in range(2):
            out[f"strict_top1_query{q}_header{w}"]=match[:,q,w]
    return out,choice


def metrics_answer(logits,gold,active=None,address_correct=None):
    margin=(logits[...,1]-logits[...,0])*(2*gold.astype(np.int16)-1)
    correct=margin>0
    effective=correct if active is None else correct&active
    out={"strict_top1":correct,"output_only_strict_complete":complete(correct),
         "strict_top1_nonabstaining":effective,"strict_complete_nonabstaining":complete(effective),
         "raw_exact_tie":margin==0,"answer_nll":np.logaddexp(0,-margin),"signed_correct_margin":margin}
    if active is not None:
        require(address_correct is not None, "E377F_hard_output_address_truth")
        require(np.all(~address_correct|active),"E377F_abstained_cannot_match_true_address")
        out.update({"abstain":~active,"wrong_address":active&~address_correct,
                    "fortuitous_correct_after_wrong_address":correct&active&~address_correct,
                    "strict_address_and_answer_complete":complete(effective&address_correct)})
    return out


def balanced_labels(gold,groups,ordinals):
    """The balanced null exchanges requested alias within an entire matched context."""
    require(np.array_equal(groups,canonical_groups(len(gold))[0])
            and np.array_equal(ordinals,canonical_groups(len(gold))[1]) and len(gold)%24==0,
            "E377F_context_block_for_balanced_label_control")
    mask=np.zeros(len(gold),dtype=bool)
    for c in range(COMPONENT_N):
        where=np.flatnonzero(groups==c)
        salts=sorted((sha256(f"kam-e377-final-balanced-requested-label-v1/{c}/{ordinals[i]}".encode()).digest(),i)
                     for i in where)
        for _,i in salts[:len(where)//2]:
            mask[i]=True
    flipped=np.where(mask[:,None,None,None],gold[:,:,::-1],gold)
    require(np.count_nonzero(mask)*2==len(mask) and np.all(flipped[mask]!=gold[mask]),
            "E377F_balanced_label_control_did_not_swap")
    return flipped


def collision_grade(classes,gold):
    require(classes.dtype==np.int32 and classes.shape==gold.shape and np.min(classes)==0
            and int(classes.max())+1==len(np.unique(classes)),"E377F_exact_feature_class_indices")
    table=np.zeros((int(classes.max())+1,6),dtype=np.int64)
    np.add.at(table,(classes.ravel(),gold.ravel()),1)
    groups=len(table)
    conflict=(table>0).sum(axis=-1)>1
    return {"strict_empirical_any_deterministic_selector_ceiling":float(table.max(axis=-1).sum()/gold.size),
            "distinct_classes":groups,"multi_label_classes":int(conflict.sum()),
            "mixed_class_rows":int(table[conflict].sum()),"rows":int(gold.size)}


def validate_truth(truth,lengths):
    require(set(truth)==set(ROLES),"E377F_separate_grade_requires_exact_roles")
    for r,row in truth.items():
        n=lengths[r]
        dims=(n,*LAYOUT)
        g,o=canonical_groups(n)
        require(np.array_equal(row["components"],g) and np.array_equal(row["ordinals"],o)
                and row["target"].shape==dims and row["target"].dtype==np.uint8
                and row["plain_equality"].shape==dims and row["plain_equality"].dtype==np.uint8,
                "E377F_typed_label_shapes_and_source_component_order")
        target_classes(row["target"])
        target_classes(row["plain_equality"])
    lit=truth[LITERAL]
    keep=lit["ordinals"]<12
    a,b=(truth[r] for r in GLOSS)
    require(np.array_equal(lit["target"],lit["plain_equality"]) and np.array_equal(a["target"],lit["target"][keep])
            and np.array_equal(b["target"],lit["target"][keep,::-1])
            and np.array_equal(a["plain_equality"],b["plain_equality"])
            and np.all((a["target"]!=b["target"])&(a["target"]!=a["plain_equality"])
                       &(b["target"]!=b["plain_equality"]))
            and np.array_equal(lit["target"][:,0,0],lit["target"][:,1,1])
            and np.array_equal(lit["target"][:,0,1],lit["target"][:,1,0])
            and np.all(lit["target"][:,0,0]!=lit["target"][:,0,1]),
            "E377F_source_program_controls_not_exact")


def evaluate(blind,oracle,truth,lengths):
    require(set(blind)==names_expected() and set(oracle)=={f"answers/{x}" for x in ANSWERS[-2:]},
            "E377F_raw_owner_output_columns_not_exact")
    validate_truth(truth,lengths)
    groups={}
    winners={}
    for role in ROLES:
        n=lengths[role]
        source=truth[role]
        gold=target_classes(source["target"])
        for name in RANKS:
            s=blind[f"rank/{role}/{name}"]
            exactly_scored(s,(n,*LAYOUT),(6,))
            metrics,predict=metrics_rank(s,gold)
            add(groups,f"rank/{role}/{name}",metrics)
            winners[(role,name)]=predict
        raw_eq=target_classes(source["plain_equality"])==gold
        add(groups,f"rank/{role}/symbolic_printed_literal_equality",
            {"strict_top1":raw_eq,"strict_complete":complete(raw_eq)})
        add(groups,f"rank/{role}/symbolic_exact_role_resolver",
            {"strict_top1":np.ones_like(raw_eq),"strict_complete":complete(np.ones_like(raw_eq))})
    a,b=GLOSS
    for name in RANKS:
        masks=[winners[(r,name)]==target_classes(truth[r]["target"]) for r in GLOSS]
        duo=complete(np.concatenate(masks,axis=-1))
        flips=complete((winners[(a,name)]!=winners[(b,name)])
                       &(winners[(a,name)]>=0)&(winners[(b,name)]>=0))
        add(groups,f"glossary_paired/{name}",{"strict_both_dictionary_correct":duo,
                                             "strict_dual_dictionary_prediction_flip":flips})
    literal=truth[LITERAL]
    n=lengths[LITERAL]
    target=target_classes(literal["target"])
    null=balanced_labels(target,literal["components"],literal["ordinals"])
    for axis in ("key","query"):
        for name in HYPER:
            s=blind[f"hybrid/{axis}/{name}"]
            exactly_scored(s,(n,2,*LAYOUT),(6,))
            guess,margin=choose(s)
            correct=guess==target[:,None]
            permuted=guess==null[:,None]
            add(groups,f"hybrid/{axis}/{name}",{"strict_both_anchors_complete":complete(correct),
                "balanced_shuffled_both_anchors_complete":complete(permuted),
                "strict_row_accuracy":correct,"strict_anchor0_complete":complete(correct[:,0]),
                "strict_anchor1_complete":complete(correct[:,1]),"strict_abstain":guess<0,"raw_exact_tie":margin==0})
    require(np.max(groups["hybrid/key/first_block/strict_both_anchors_complete"])==0.0,
            "E377F_first_block_cannot_follow_swapped_keys_support")
    address_equivalence={str(i):collision_grade(blind[f"collision/{i}"],target) for i in (0,1)}
    require(address_equivalence["0"]["strict_empirical_any_deterministic_selector_ceiling"]<=.5,
            "E377F_structural_first_block_header_collision_ceiling")
    for name in ANSWERS:
        score=(oracle if name in ANSWERS[-2:] else blind)[f"answers/{name}"]
        exactly_scored(score,(n,*LAYOUT),(2,))
        gold=literal["answer"]
        require(gold.shape==(n,*LAYOUT) and gold.dtype==np.uint8 and np.isin(gold,(0,1)).all(),
                "E377F_genuine_binary_answer_scope")
        chosen=winners[(LITERAL,{"stock_ranked":"stock_dot","learned_ranked":"actual"}[name])] if name in (
            "stock_ranked","learned_ranked") else None
        metrics = metrics_answer(score,gold) if chosen is None else metrics_answer(score,gold,chosen>=0,chosen==target)
        add(groups,f"answers/{name}",metrics)
    return groups,address_equivalence


def bootstrap_draws(draws=DRAWS):
    rng=np.random.Generator(np.random.PCG64(RESAMPLE_SEED))
    return (rng.integers(0,COMPONENT_N,size=(draws,COMPONENT_N)),
            rng.integers(0,MODEL_N,size=(draws,MODEL_N)),
            rng.integers(0,COMPONENT_N,size=(draws,COMPONENT_N)))


def details(arr,draws=None,scale=1.):
    require(arr.shape==(MODEL_N,FAMILY_N,COMPONENT_N) and np.isfinite(arr).all(),
            "E377F_missing_conditional_metric_cell")
    x=arr.mean(axis=1)*scale
    raw={"point":float(x.mean()),"by_seed":x.mean(axis=1).tolist(),
         "by_family":(arr.mean(axis=(0,2))*scale).tolist(),
         "leave_one_seed_out":[float(np.delete(x,i,axis=0).mean()) for i in range(MODEL_N)],
         "strictly_positive_seed_count":int((x.mean(axis=1)>0).sum())}
    if draws is not None:
        g,s,f=draws
        crosses=x[s[:,:,None],g[:,None,:]].mean(axis=(1,2),dtype=np.float64)
        fixed=x[:,f].mean(axis=(0,2),dtype=np.float64)
        raw["crossed_conditional_95"]=np.quantile(crosses,[.025,.975]).tolist()
        raw["fixed_seed_conditional_95"]=np.quantile(fixed,[.025,.975]).tolist()
    return raw


def reduce(graded):
    require(len(graded)==20 and all(set(x)==set(graded[0]) for x in graded),
            "E377F_all_20_ordered_final_cell_metrics")
    metrics={name:np.stack([cell[name] for cell in graded]).reshape(MODEL_N,FAMILY_N,COMPONENT_N)
             for name in graded[0]}
    draws=bootstrap_draws()
    primary="rank/final_literal/actual/strict_complete"
    context="hybrid/key/actual/strict_both_anchors_complete"
    answer="answers/learned_ranked/strict_complete_nonabstaining"
    controls={"address_minus_stock_dot":(primary,"rank/final_literal/stock_dot/strict_complete"),
              "address_minus_query_only":(primary,"rank/final_literal/query_only/strict_complete"),
              "address_minus_key_mismatch":(primary,"rank/final_literal/key_mismatch/strict_complete"),
              "context_key_minus_mismatch":(context,"hybrid/key/key_mismatch/strict_both_anchors_complete"),
              "native_learned_hard_minus_stock_hard":(answer,"answers/stock_ranked/strict_complete_nonabstaining")}
    precision={k:details(metrics[a]-metrics[b],draws,100.) for k,(a,b) in controls.items()}
    secure=lambda row: row["point"]>=10. and row["crossed_conditional_95"][0]>0. and row["strictly_positive_seed_count"]>=4
    # Exact strict-complete grid uses 24 contexts in each component. Avoid a
    # one-bit float threshold change on the fixed 45% and +10-point boundaries.
    successes=lambda name:round(float(metrics[name].sum()*24))
    total=20*COMPONENT_N*24
    for k,(a,b) in controls.items():
        delta=successes(a)-successes(b)
        record=precision[k]
        record["point"]=100.*delta/total
        record["exact_complete_context_count_difference"]=delta
        by_seed=np.rint((metrics[a]-metrics[b]).sum(axis=(1,2))*24).astype(np.int64)
        record["strictly_positive_seed_count"]=int((by_seed>0).sum())
    address_gate=bool(successes(primary)*100>=45*total and
                      all(secure(precision[name]) for name in controls if name.startswith("address_")))
    key_gate=bool(successes(context)*100>=45*total and secure(precision["context_key_minus_mismatch"]))
    output_gate=bool(address_gate and key_gate and secure(precision["native_learned_hard_minus_stock_hard"]))
    keep={primary,context,answer}|{b for _,b in controls.values()}
    absval={name:details(x,draws if name in keep else None,1.) if name in keep or
            name.endswith(("/strict_complete","/strict_both_anchors_complete","/strict_complete_nonabstaining",
                           "/strict_both_dictionary_correct")) else float(x.mean()) for name,x in metrics.items()}
    return {"fixed_architecture_families":4,"paired_fit_seeds":5,"fixed_unordered_pair_components":12,
            "literal_complete_context_trials":total,"bootstrap_draws":DRAWS,"bootstrap_pcg64_seed":RESAMPLE_SEED,
            "bootstrap_scope":"shared paired group/seed indices, conditioned on four families and generated alias roster",
            "fixed_seed_interval_draws_use_independent_next_group_draws":True,
            "absolute_metrics":absval,"paired_effect_percentage_points":precision,
            "decisions":{"registered_literal_address_readable":address_gate,
                         "registered_contextual_key_following":key_gate,
                         "registered_practical_native_answer_rescue":output_gate}}

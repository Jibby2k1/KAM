"""Numerical PIQA grader. Input custody is separate from this pure reducer."""

from math import isfinite

import numpy as np

from common_e346 import CONTINUATION, MODES, ROWS, coordinates
from source_e346 import require


SEEDS = (731201, 731211, 731221)
PAIRS = ((1,2),(3,4),(5,6))  # KAM, dot in the owner-locked seven-slot order.
DRAWS, GROUP_SEED, SEED_SEED = 8192, 346137, 346139
FLOAT32_MAX = float(np.finfo(np.float32).max)
NORMALIZATIONS = ("raw", "character", "token")
ALPHA_FLAGS = (
    "native", "mirror", "pooled", "both", "center_loss", "strict_center_loss", "boundary_center_loss",
    "native_rescue", "native_spoil", "mirror_rescue", "mirror_spoil",
    "native_pooled_flip", "mirror_pooled_flip", "native_tie", "mirror_tie", "pooled_tie",
    "native_displayed_first", "mirror_displayed_first", "layout_disagreement",
)
ALPHA_MOMENTS = ("center", "abs_center", "signed_halfgap", "abs_halfgap")
ALPHA_LOSSES = ("native_conditional_nll", "mirror_conditional_nll", "pooled_conditional_nll")


def native_number(x):
    try:
        return type(x) in (float,int) and isfinite(x)
    except OverflowError:
        return False


def blind_geometry(blind_rows):
    """Extract lengths only from the caller's already-authenticated 1,838 blind rows."""
    n=ROWS
    require(type(blind_rows) is list and len(blind_rows)==len(coordinates(n)), "PIQA_blind_geometry_count_changed")
    ch=[[None,None] for _ in range(n)]
    tok={mode:[[0,0] for _ in range(n)] for mode in CONTINUATION}
    for row,key in zip(blind_rows,coordinates(n),strict=True):
        i,mode,s=key
        require(type(row) is dict and (row.get("ordinal"),row.get("mode"),row.get("solution"))==key,
                "PIQA_blind_geometry_coordinate_changed")
        if mode in CONTINUATION:
            q,p,chars=row.get("tokens"),row.get("prefix"),row.get("chars")
            require(type(q) is list and type(p) is int and 0<p<len(q)<4096 and
                    type(chars) is int and 0<chars<=16000,"PIQA_blind_geometry_length_invalid")
            if mode=="full":
                ch[i][s]=chars
            else:
                require(ch[i][s]==chars,"PIQA_hidden_goal_character_length_changed")
            tok[mode][i][s]=len(q)-p
    return ch,tok


def check_metadata(labels, components, chars, target_tokens, n):
    require(type(labels) in (list,tuple) and len(labels)==n and
            all(type(y) is int and y in (0,1) for y in labels),"invalid_PIQA_original_gold_classes")
    require(type(components) in (list,tuple) and components and all(
        type(comp) in (tuple,list) and comp and all(type(i) is int and 0<=i<n for i in comp)
        and list(comp)==sorted(set(comp)) for comp in components),"invalid_exact_PIQA_component_roster")
    require([comp[0] for comp in components]==sorted(comp[0] for comp in components)
            and sorted(j for comp in components for j in comp)==list(range(n)),"PIQA_groups_do_not_partition_rows")

    def exact_pos_pairs(x, cap):
        return type(x) in (tuple,list) and len(x)==n and all(
            type(item) in (tuple,list) and len(item)==2 and all(type(v) is int and 0<v<=cap for v in item) for item in x)

    require(exact_pos_pairs(chars,16000) and type(target_tokens) is dict and set(target_tokens)==set(CONTINUATION)
            and all(exact_pos_pairs(a,4095) for a in target_tokens.values()),"invalid_expected_PIQA_score_geometries")
    return np.asarray(labels,dtype=np.int64), np.asarray(chars,dtype=np.float64), {
        k:np.asarray(v,dtype=np.float64) for k,v in target_tokens.items()}


def slot_order(score_rows):
    if type(score_rows) is dict:
        require(all(type(k) is int for k in score_rows) and set(score_rows)==set(range(7)), "incomplete_PIQA_slot_index")
        score_rows=[score_rows[k] for k in range(7)]
    require(type(score_rows) in (tuple,list) and len(score_rows)==7,"PIQA_requires_exact_seven_model_slots")
    return score_rows


def parsed_scores(wire, n, chars, counts):
    require(type(wire) is list and len(wire)==6*n,"PIQA_score_row_count_changed")
    raw={mode:np.empty((n,2),dtype=np.float64) for mode in MODES}
    for row,expected in zip(wire,coordinates(n),strict=True):
        i,mode,s=expected
        require(type(row) is dict and type(row.get("ordinal")) is int and type(row.get("solution")) is int
                and (row["ordinal"],row.get("mode"),row["solution"])==expected,"PIQA_score_coordinate_changed")
        if mode in CONTINUATION:
            require(set(row)=={"ordinal","mode","solution","logprob_sum","target_tokens","chars"}
                    and type(row["target_tokens"]) is int and type(row["chars"]) is int
                    and row["target_tokens"]==counts[mode][i,s] and row["chars"]==chars[i,s]
                    and native_number(row["logprob_sum"]) and -FLOAT32_MAX<=row["logprob_sum"]<=0,
                    "PIQA_continuation_score_or_sealed_lengths_invalid")
            raw[mode][i,s]=row["logprob_sum"]
        else:
            v=row.get("logits")
            require(set(row)=={"ordinal","mode","solution","logits"} and type(v) is list and len(v)==2
                    and all(native_number(x) and abs(x)<=FLOAT32_MAX for x in v),
                    "PIQA_single_letter_logits_invalid")
            raw[mode][i]=v
    return raw


def conditional_nll(gap, y):
    margin=(1-2*y)*gap
    require(np.isfinite(margin).all(),"PIQA_nonfinite_aligned_score_margin")
    loss=np.logaddexp(0.,-margin)
    require(np.isfinite(loss).all(),"PIQA_nonfinite_two_choice_NLL")
    return loss


def accuracy_rows(scores,y):
    # Strict ordering of the two scores preserves exact first-option tie handling.
    gap=scores[:,0]-scores[:,1]
    flags=(scores[:,0]<scores[:,1]).astype(np.int64)==y
    return {"correct":flags, "ties":scores[:,0]==scores[:,1], "conditional_nll":conditional_nll(gap,y)}


def letter_rows(raw, y):
    native, mirror=raw["letter-native"],raw["letter-mirror"]
    d0,d1=native[:,0]-native[:,1],mirror[:,0]-mirror[:,1]
    sign=1-2*y
    c=d0/2+d1/2
    align=d0/2-d1/2
    h=sign*align
    # Compare gaps directly for classifications. Exact boundary membership is
    # determined by a zero endpoint gap, not by rounded displayed moments.
    direct0=(d0<0).astype(np.int64)
    direct1=(d1>=0).astype(np.int64)
    pooled=(d0<d1).astype(np.int64)
    n,m,p=direct0==y,direct1==y,pooled==y
    both=n&m
    lose=p&~both
    boundary=lose&((d0==0)|(d1==0))
    strict=lose&~boundary
    flags={
        "native":n,"mirror":m,"pooled":p,"both":both,"center_loss":lose,"strict_center_loss":strict,
        "boundary_center_loss":boundary,"native_rescue":n&~p,"native_spoil":p&~n,
        "mirror_rescue":m&~p,"mirror_spoil":p&~m,"native_pooled_flip":n!=p,"mirror_pooled_flip":m!=p,
        "native_tie":d0==0,"mirror_tie":d1==0,"pooled_tie":d0==d1,
        "native_displayed_first":d0>=0,"mirror_displayed_first":d1>=0,
        "layout_disagreement":direct0!=direct1,
    }
    require(np.array_equal(p.astype(np.int64)-lose,both) and np.array_equal(lose,strict|boundary)
            and np.array_equal(p.astype(np.int64)+flags["native_rescue"]-flags["native_spoil"],n)
            and np.array_equal(p.astype(np.int64)+flags["mirror_rescue"]-flags["mirror_spoil"],m),
            "PIQA_exact_letter_decomposition_failed")
    losses={"native_conditional_nll":conditional_nll(d0,y),"mirror_conditional_nll":conditional_nll(-d1,y),
            "pooled_conditional_nll":conditional_nll(align,y)}
    return flags, {"center":c,"abs_center":np.abs(c),"signed_halfgap":h,"abs_halfgap":np.abs(h)}, losses


def score_records(raw,y,chars,tokens):
    continuations={}
    for mode in CONTINUATION:
        sums=raw[mode]
        candidates={"raw":sums,"character":sums/chars,"token":sums/tokens[mode]}
        continuations[mode]={norm:accuracy_rows(cand,y) for norm,cand in candidates.items()}
    letters,moments,losses=letter_rows(raw,y)
    return continuations,letters,moments,losses


def mean(a, mask):
    return None if not mask.any() else float(a[mask].mean())


def per_reader_report(data, scopes):
    continuation,flags,moments,losses=data
    shown={}
    letters={}
    for name,mask in scopes.items():
        shown[name]={mode:{norm:{"correct":int(metrics["correct"][mask].sum()),
                                "accuracy":mean(metrics["correct"],mask),"exact_ties":int(metrics["ties"][mask].sum()),
                                "two_score_conditional_nll":mean(metrics["conditional_nll"],mask)}
                            for norm,metrics in panel.items()}
                     for mode,panel in continuation.items()}
        c,h=moments["center"][mask],moments["signed_halfgap"][mask]
        letters[name]={"rows":int(mask.sum()),"counts":{k:int(v[mask].sum()) for k,v in flags.items()},
            "accuracies":{k:mean(flags[k],mask) for k in ("native","mirror","pooled","both")},
            "two_score_conditional_nll":{k:mean(v,mask) for k,v in losses.items()},
            "displayed_center_and_aligned_gold_margins":{**{k+"_mean":mean(v,mask) for k,v in moments.items()},
                 "center_population_sd":float(c.std()) if len(c) else None,
                 "signed_halfgap_population_sd":float(h.std()) if len(h) else None}}
    vis={name:{norm: {
        "accuracy_full_minus_hide_goal":mean(continuation["full"][norm]["correct"].astype(np.float64)-
                                              continuation["hide-goal"][norm]["correct"],mask),
        "conditional_nll_hide_goal_minus_full":mean(continuation["hide-goal"][norm]["conditional_nll"]-
                                                    continuation["full"][norm]["conditional_nll"],mask)}
         for norm in NORMALIZATIONS} for name,mask in scopes.items()}
    return {"continuation":shown,"alphabetic":letters,"goal_visibility_change":vis}


def flat(data):
    continuation,flags,moments,losses=data
    items={}
    for mode,readout in continuation.items():
        for norm,lane in readout.items():
            items[f"{mode}/{norm}/accuracy"]=lane["correct"].astype(np.float64)
            items[f"{mode}/{norm}/two_score_conditional_nll"]=lane["conditional_nll"]
    for name in NORMALIZATIONS:
        full,hidden=(continuation[mode][name] for mode in CONTINUATION)
        items[f"goal_visibility/{name}/accuracy_full_minus_hide"]=full["correct"].astype(np.float64)-hidden["correct"]
        items[f"goal_visibility/{name}/nll_hide_minus_full"]=hidden["conditional_nll"]-full["conditional_nll"]
    items.update({f"letter/{k}":a.astype(np.float64) for k,a in flags.items()})
    items.update({f"letter/{k}":a for k,a in losses.items()})
    items.update({f"letter/{k}_mean":a for k,a in moments.items()})
    return items


def verify_decomposition(values, names):
    index={name:i for i,name in enumerate(names)}
    a=lambda name:values[...,index["letter/"+name]]
    checks=(a("both")-(a("pooled")-a("center_loss")),
            a("center_loss")-a("strict_center_loss")-a("boundary_center_loss"),
            a("native")-(a("pooled")+a("native_rescue")-a("native_spoil")),
            a("mirror")-(a("pooled")+a("mirror_rescue")-a("mirror_spoil")))
    require(all(np.allclose(err,0,atol=1e-12,rtol=0) for err in checks),
            "PIQA_grouped_paired_center_decomposition_failed")


def group_indices(groups,n):
    outcome=np.empty(n,dtype=np.int64)
    for i, group in enumerate(groups):
        outcome[list(group)]=i
    return outcome


def grouped(fit, scopes, groups, draws, *, selections=None):
    f=[flat(x) for x in fit]
    names=list(f[0])
    full=np.stack([np.stack([f[ki][name]-f[di][name] for name in names],axis=1) for ki,di in PAIRS],axis=1)
    require(np.isfinite(full).all(),"PIQA_nonfinite_matched_model_effect")
    verify_decomposition(full,names)
    n,_,m=full.shape
    gi=group_indices(groups,n)
    report={}
    if selections is not None:
        picked,seed_indices=np.asarray(selections[0],dtype=np.int64),np.asarray(selections[1],dtype=np.int64)
        require(picked.shape==(draws,len(groups)) and seed_indices.shape==(draws,3) and
                np.all((0<=picked)&(picked<len(groups))) and np.all((0<=seed_indices)&(seed_indices<3)),
                "invalid_generated_PIQA_bootstrap_selection")
    for label,mask in scopes.items():
        out={"rows":int(mask.sum()),"participating_groups":int(len(np.unique(gi[mask]))),"paired_contrasts":{}}
        report[label]=out
        if not mask.any():
            out.update({"nonempty_draws":0,"empty_draws":draws})
            continue
        comp_n=np.bincount(gi[mask],minlength=len(groups))
        comp=np.zeros((len(groups),3*m),dtype=np.float64)
        np.add.at(comp,gi[mask],full[mask].reshape(-1,3*m))
        fixed=[]
        crossed=[]
        rng=np.random.Generator(np.random.PCG64(GROUP_SEED))
        rng_seeds=np.random.Generator(np.random.PCG64(SEED_SEED))
        for offset in range(0,draws,128):
            k=min(128,draws-offset)
            if selections is None:
                grab=rng.integers(len(groups),size=(k,len(groups)))
                select_seed=rng_seeds.integers(3,size=(k,3))
            else:
                grab=picked[offset:offset+k]
                select_seed=seed_indices[offset:offset+k]
            freq=np.stack([np.bincount(row,minlength=len(groups)) for row in grab]).astype(np.float64)
            denominator=freq@comp_n
            have=denominator>0
            if have.any():
                all_sums=(freq[have]@comp).reshape(-1,3,m)/denominator[have,None,None]
                verify_decomposition(all_sums,names)
                one_fixed=all_sums.mean(1)
                one_cross=all_sums[np.arange(len(all_sums))[:,None],select_seed[have]].mean(1)
                verify_decomposition(one_fixed,names)
                verify_decomposition(one_cross,names)
                fixed.append(one_fixed)
                crossed.append(one_cross)
        observed=full[mask].mean(0)
        keep=sum(len(x) for x in fixed)
        out.update({"nonempty_draws":keep,"empty_draws":draws-keep})
        fixed_q=(np.quantile(np.concatenate(fixed),(.025,.975),axis=0,method="linear") if keep else None)
        crossed_q=(np.quantile(np.concatenate(crossed),(.025,.975),axis=0,method="linear") if keep else None)
        for j,name in enumerate(names):
            out["paired_contrasts"][name]={"point_KAM_minus_dot":float(observed[:,j].mean()),
                "each_seed":{str(seed):float(each) for seed,each in zip(SEEDS,observed[:,j],strict=True)},
                "fixed_seed_paired_group_interval_95":None if fixed_q is None else fixed_q[:,j].tolist(),
                "crossed_seed_group_sensitivity_interval_95":None if crossed_q is None else crossed_q[:,j].tolist()}
    return report


def _grade(score_rows, labels, components, expected_chars, expected_target_tokens, *, n, draws, selections=None):
    y,chars,tok=check_metadata(labels,components,expected_chars,expected_target_tokens,n)
    scopes={"all":np.ones(n,dtype=bool),"official_0":y==0,"official_1":y==1}
    fit=[score_records(parsed_scores(w,n,chars,tok),y,chars,tok) for w in slot_order(score_rows)]
    per_reader=[per_reader_report(row,scopes) for row in fit]
    boot=grouped(fit,scopes,components,draws,selections=selections)
    primary=[r["continuation"]["all"]["full"]["character"]["accuracy"] for r in per_reader]
    paired=boot["all"]["paired_contrasts"]["full/character/accuracy"]
    kam=float(np.mean([primary[k] for k,_ in PAIRS]))
    dot=float(np.mean([primary[d] for _,d in PAIRS]))
    require(abs(kam-dot-paired["point_KAM_minus_dot"])<=1e-12,"PIQA_primary_slot_or_pair_difference_failed")
    class_counts={k:int(m.sum()) for k,m in scopes.items() if k!="all"}
    by_pair={}
    for seed,(ki,di) in zip(SEEDS,PAIRS,strict=True):
        model={}
        for g,mask in scopes.items():
            transitions={}
            for lane in ("native","mirror","pooled","both"):
                k,d=(fit[ix][1][lane][mask] for ix in (ki,di))
                a={"KAM_only_correct":int((k&~d).sum()),"dot_only_correct":int((d&~k).sum()),
                   "both_correct":int((k&d).sum()),"both_wrong":int((~k&~d).sum())}
                require(sum(a.values())==int(mask.sum()),"PIQA_paired_answer_transition_count_invalid")
                transitions[lane]=a
            model[g]=transitions
        by_pair[str(seed)]=model
    return {"study":"kam-e346-piqa-matched-reader-metrics-v1","native_validation_rows":n,
            "official_class_counts":class_counts,"slot_order":{"untouched":0,
                "matched_seed_pairs_KAM_then_dot":[{"seed":s,"slots":list(p)} for s,p in zip(SEEDS,PAIRS,strict=True)]},
            "primary_character_normalized_accuracy":{"mode":"full","denominator":n,
                  "untouched":primary[0],"KAM_mean":kam,"dot_mean":dot,"paired":paired},
            "per_reader":per_reader,"alphabetic_paired_correctness_transitions":by_pair,
            "fixed_exact_duplicate_graph":{"components":len(components),"max_component_rows":max(map(len,components)),
                "draws":draws,"group_seed_PCG64":GROUP_SEED,"crossed_seed_PCG64":SEED_SEED,
                "whole_groups_with_row_weighted_scores":True},
            "paired_uncertainty":boot,"all_retained_rows_and_scores_have_owner_custody":True,
            "raw_prediction_labels_or_group_members_emitted":False}


def grade(score_rows, labels, components, expected_chars, expected_target_tokens):
    """Grade seven already authenticated model trajectories on all official PIQA validation rows."""
    return _grade(score_rows,labels,components,expected_chars,expected_target_tokens,n=ROWS,draws=DRAWS)

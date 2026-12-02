"""Exact complete-group grade and paired bootstrap of admissible readouts."""
import numpy as np

from metric_e394 import HYBRID, METHODS
from probe_e377 import choose, nll_numpy, target_classes
from source_e377 import LAYOUT, require
from source_e394 import GLOSS_ROLES, HELD, SIZE

BOOT=8192
SEED=394131


def complete(a):
    return a.reshape(len(a),-1).all(axis=1)


def group_avg(a):
    require(len(a)%12==0 and np.isfinite(a).all(),"E394_ineligible_group_metric")
    return a.reshape(len(a)//12,-1).mean(axis=1)


def grade_cell(scores,truth):
    require(tuple(scores)==tuple(truth)==HELD,"E394_fixed_held_role_order")
    out={}
    rank_picks={}
    for role in HELD:
        form=(SIZE[role],*LAYOUT)
        one=scores[role]
        gold=target_classes(truth[role]["target"])
        require(gold.shape==form and set(one)=={f"rank/{name}" for name in METHODS}|(
               {f"{axis}_anchor/{name}" for axis in ("key","query") for name in HYBRID} if role=="literal" else set()),
                "E394_exact_held_score_grid")
        for method in METHODS:
            key=f"rank/{method}"
            s=one[key]
            require(s.shape==(*form,6),"E394_exact_complete_six_slot_score")
            pick,margin=choose(s)
            rank_picks[(role,method)]=pick
            hit=pick==gold
            correct=np.take_along_axis(s,gold[...,None],axis=-1)[...,0]
            data={"complete":complete(hit),"row":hit,"abstain":pick<0,"raw_ties":margin==0,
                  "candidate_margin":margin,"signed_margin":correct-np.where(
                      np.eye(6,dtype=bool)[gold],-np.inf,s).max(axis=-1),"nll":nll_numpy(s,gold)}
            for name,a in data.items():
                out[f"{role}/{method}/{name}"]=group_avg(a)
        literal=target_classes(truth[role]["literal"])==gold
        require(np.all(literal if role=="literal" else ~literal),"E394_oracle_literality_reversal_custody")
        out[f"{role}/symbolic_literal/complete"]=group_avg(complete(literal))
        out[f"{role}/symbolic_typed_oracle/complete"]=group_avg(np.ones(len(literal)))
        if role=="literal":
            for axis in ("key","query"):
                for method in HYBRID:
                    s=one[f"{axis}_anchor/{method}"]
                    require(s.shape==(len(gold),2,*LAYOUT,6),"E394_anchor_exact_two_roles")
                    pred,_=choose(s)
                    win=pred==gold[:,None]
                    for metric,values in {"complete":complete(win),"row":win,
                                          "anchor0_complete":complete(win[:,0]),"anchor1_complete":complete(win[:,1])}.items():
                        out[f"{axis}_anchor/{method}/{metric}"]=group_avg(values)
    require(out["key_anchor/first_block/complete"].sum()==0.,"E394_cannot_read_swapped_K_at_exact_first_block")
    a,b=GLOSS_ROLES
    x,y=(target_classes(truth[r]["target"]) for r in (a,b))
    require(np.array_equal(x,y[:,::-1]) and np.all(x!=y) and
            np.array_equal(truth[a]["literal"],truth[b]["literal"]),
            "E394_glossary_role_pair_label_alignment")
    for method in METHODS:
        A,B=(rank_picks[(r,method)] for r in (a,b))
        for name,v in {
            "both_complete":complete((A==x)&(B==y)),
            "complete_prediction_reversal":complete((A!=B)&(A>=0)&(B>=0)),
            "two_form_correct_rows":(A==x)&(B==y),
        }.items():
            out[f"gloss_pair/{method}/{name}"]=group_avg(v)
    return out


def draw_indices():
    g=np.random.Generator(np.random.PCG64(SEED))
    results={}
    for groups in (12,6):
        results[groups]=(g.integers(0,5,size=(BOOT,5)),g.integers(0,groups,size=(BOOT,groups)))
    return results


def stats(a,draws=None,scale=1.):
    require(a.ndim==3 and a.shape[:2]==(5,4) and a.shape[2] in (6,12)
            and np.isfinite(a).all(),"E394_exact_paired_grid")
    conditioned=a.mean(axis=1)*scale
    out={"point":float(conditioned.mean()),"by_seed":conditioned.mean(axis=1).tolist(),
         "by_family":(a.mean(axis=(0,2))*scale).tolist(),
         "leave_one_seed_out":[float(np.delete(conditioned,j,axis=0).mean()) for j in range(5)]}
    if draws is not None:
        seeds,groups=draws[a.shape[2]]
        dist=conditioned[seeds[:,:,None],groups[:,None,:]].mean(axis=(1,2))
        out["conditional_crossed_95"]=np.quantile(dist,[.025,.975]).tolist()
    return out


def reduce_cells(cells):
    require(len(cells)==20 and all(set(c)==set(cells[0]) for c in cells),"E394_exact_canonical_final_cells")
    table={k:np.stack([c[k] for c in cells]).reshape(5,4,-1) for k in cells[0]}
    key_axis="key_anchor/aligned/complete"
    main="literal/aligned/complete"
    controls={c:(main,f"literal/{c}/complete") for c in ("raw_cosine","inverse_cosine","white_distance","key_mismatch","position_only")}
    controls["key_anchor_mismatch"]=(key_axis,"key_anchor/key_mismatch/complete")
    draws=draw_indices()
    effects={}
    denom=20*12*12
    count=lambda k:int(round(float(table[k].sum()*12)))
    for name,(lhs,rhs) in controls.items():
        diff=table[lhs]-table[rhs]
        stat=stats(diff,draws,100.)
        delta=count(lhs)-count(rhs)
        stat["point"]=100.*delta/denom
        stat["exact_complete_context_count_difference"]=delta
        stat["favorable_fits"]=int((np.rint(diff.sum(axis=(1,2))*12)>0).sum())
        stat["passed"]=bool(delta*100>=10*denom and stat["conditional_crossed_95"][0]>0. and stat["favorable_fits"]>=4)
        effects[name]=stat
    literal_ok=bool(count(main)*100>=30*denom and all(
        effects[name]["passed"] for name in controls if name!="key_anchor_mismatch"))
    key_ok=bool(count(key_axis)*100>=25*denom and effects["key_anchor_mismatch"]["passed"])
    important=(main,key_axis,"gloss_pair/aligned/both_complete")
    absolute={k:stats(x,draws if k in important else None) if k.endswith(
        ("/complete","/both_complete","/anchor0_complete","/anchor1_complete")) else float(x.mean())
              for k,x in table.items()}
    return {"study":"kam-e394-position-normalized-alias-matching-v1",
            "design":{"models":20,"families":4,"paired_fit_seeds":5,"literal_components":12,"glossary_components":6,
                      "literal_context_trials":denom,"glossary_context_trials":20*6*12,
                      "conditional_bootstrap_seed":SEED,"conditional_bootstrap_draws":BOOT},
            "absolute_metrics":absolute,"paired_complete_differences_pp":effects,
            "decisions":{"literal_readability_passed":literal_ok,"contextual_key_following_passed":key_ok,
                         "both_registered_primary_gates_passed":literal_ok and key_ok,
                         "glossary_scope":"descriptive only, no promotion of either gate"}}

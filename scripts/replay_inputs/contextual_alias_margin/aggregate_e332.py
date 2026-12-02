"""Crossed fixed-seed summaries from safe per-fit component reductions."""

import numpy as np

from margins_e332 import PAIRINGS, require


DRAWS = 8192
DRAW_SEED = 332071


def design():
    rng = np.random.Generator(np.random.PCG64(DRAW_SEED))
    picks = rng.integers(12, size=(DRAWS,12))
    return np.stack([np.bincount(one,minlength=12) for one in picks])


def array(report, width, mode, field):
    values = report["by_width"][str(width)]["paired_component_reductions"][mode]
    require(len(values)==12 and all(x["contexts"]==32 for x in values),
            "incomplete_matched_original_component_denominator")
    for row in values:
        require(0<=row["strict_terms"]<=256 and 0<=row["complete_contexts"]<=32 and
                0<=row["first_alias_strict_terms"]<=128 and
                0<=row["query_robust"] and 0<=row["key_robust"] and
                row["query_robust"]+row["key_robust"]<=row["strict_terms"] and
                0<=row["contexts_with_any_reversal"]<=32 and
                np.isfinite(row["signed_query_minus_key_sum"]),
                "invalid_per_fit_component_reduction")
    return np.asarray([x[field] for x in values],dtype=np.float64)


def interval(point, draw):
    require(point.shape==(12,) and np.isfinite(point).all(),"bad_paired_component_effect")
    estimates = draw @ point / 12
    return {"point_pp":100*float(point.mean()),"paired_component_interval_95_pp":
            (100*np.quantile(estimates,(.025,.975))).tolist()}


def family_seed_values(cell, seeds, families):
    by_seed = {str(seed):100*float(np.stack([cell[seed,a] for a in families]).mean()) for seed in seeds}
    by_family = {a:100*float(np.stack([cell[s,a] for s in seeds]).mean()) for a in families}
    loo = [100*float(np.stack([cell[s,a] for s in seeds if s!=drop for a in families]).mean()) for drop in seeds]
    return by_seed, by_family, [min(loo),max(loo)]


def contrast(p, rows, width, objective, control, scope, field, denom, draw, comparison):
    arms, seeds = tuple(p["arms"]),tuple(p["paired_seeds"])
    cells = {(s,a):(array(rows[s,a,objective],width,scope,field) -
                    array(rows[s,a,control],width,comparison,field))/denom for s in seeds for a in arms}
    by_seed,by_family,loo = family_seed_values(cells,seeds,arms)
    result = interval(np.stack(list(cells.values())).mean(0),draw)
    result.update({"positive_seeds":sum(v>0 for v in by_seed.values()),
                   "family_points_pp":by_family,"paired_seed_points_pp":by_seed,
                   "leave_one_seed_out_min_max_pp":loo})
    return result


def ratio_scope(rows,p,width,objective,draw,*,families=None,seeds=None):
    families = tuple(p["arms"]) if families is None else families
    seeds = tuple(p["paired_seeds"]) if seeds is None else seeds
    cells = [rows[s,a,objective] for a in families for s in seeds]
    fetch = lambda field: np.stack([array(r,width,"true_swap",field) for r in cells]).sum(0)
    usable = fetch("strict_terms")
    q,k,mid = (fetch(f) for f in ("query_robust","key_robust","signed_query_minus_key_sum"))
    values = {"successful_pairs":int(usable.sum()),"components_with_success":int((usable>0).sum()),
              "fit_contexts_with_any_success":int(fetch("contexts_with_any_reversal").sum()),
              "fixed_seed_and_family_cells":len(cells)}
    # Sufficient original-context lower bound without counting repeats across fits.
    paired_with_context = [int(array(cell,width,"true_swap","contexts_with_any_reversal").sum()) for cell in cells]
    conservative_original_contexts = max(paired_with_context)
    values.update({"distinct_original_success_contexts_conservative_lower_bound":conservative_original_contexts,
                   "query_robust_share":None,"key_robust_share":None,
                   "query_minus_key_mean_signed_midpoint":None,"query_minus_key_share_point_pp":None,
                   "query_minus_key_share_central95_pp":None,"conditional_defined_draws":None,
                   "dominant_cross_score_interpretation":None})
    if not usable.sum():
        return values
    values.update({"query_robust_share":float(q.sum()/usable.sum()),
                   "key_robust_share":float(k.sum()/usable.sum()),
                   "query_minus_key_mean_signed_midpoint":float(mid.sum()/usable.sum())})
    gap = 100*(q-k).sum()/usable.sum()
    values["query_minus_key_share_point_pp"] = float(gap)
    if conservative_original_contexts<24 or (usable>0).sum()<6:
        return values
    denominator = draw@usable
    numerator = draw@(q-k)
    defined = denominator>0
    values["conditional_defined_draws"] = int(defined.sum())
    if defined.sum()<8000:
        return values
    ci = np.quantile(100*numerator[defined]/denominator[defined],(.025,.975)).tolist()
    values["query_minus_key_share_central95_pp"] = ci
    if gap>=10 and ci[0]>0 and mid.sum()>0:
        values["dominant_cross_score_interpretation"] = "query_robust"
    elif gap<=-10 and ci[1]<0 and mid.sum()<0:
        values["dominant_cross_score_interpretation"] = "key_robust"
    return values


def reduce(p, rows):
    arms,seeds = tuple(p["arms"]),tuple(p["paired_seeds"])
    objectives = ("answer-only","true-address","sham-address")
    require(set(rows)=={(s,a,o) for s in seeds for a in arms for o in objectives} and len(rows)==60,
            "incomplete_60_cell_telemetry")
    draw = design()
    results = {}
    for width in (48,80):
        nominal = {name:contrast(p,rows,width,"true-address",control,"true_swap","strict_terms",32*8,draw,"true_swap")
                   for name,control in (("true_minus_answer","answer-only"),("true_minus_training_sham","sham-address"))}
        shams = contrast(p,rows,width,"true-address","true-address","true_swap","strict_terms",32*8,draw,"sham_swap")
        gate = all(x["point_pp"]>=5 and x["paired_component_interval_95_pp"][0]>0 and x["positive_seeds"]>=4
                   for x in nominal.values()) and shams["paired_component_interval_95_pp"][0]>0
        second = {}
        for name,field,denom in (("complete_equality","complete_contexts",32),("first_alias","first_alias_strict_terms",32*4)):
            second[name] = {o:contrast(p,rows,width,"true-address",o,"true_swap",field,denom,draw,"true_swap")
                            for o in ("answer-only","sham-address")}
        results[str(width)] = {
            "matched_second_block_equality":nominal,"true_training_true_swap_minus_nonrequested_swap":shams,
            "registered_localization_gate_at_this_width":bool(gate),
            "secondary_strict_statistics":second,
            "conditional_cross_score_route_by_objective":{o:ratio_scope(rows,p,width,o,draw) for o in objectives},
            "conditional_cross_score_route_true_address_by_family":{
                arm:ratio_scope(rows,p,width,"true-address",draw,families=(arm,)) for arm in arms
            },
            "averages_by_family_and_objective":{},
        }
        average = results[str(width)]["averages_by_family_and_objective"]
        for a in arms:
            average[a] = {}
            for o in objectives:
                selected = [rows[s,a,o] for s in seeds]
                paired_controls = {mode:100*float(np.stack([array(r,width,mode,"strict_terms") for r in selected]).mean())/(32*8)
                                   for mode in PAIRINGS}
                paired_controls["shuffled_target"] = 100*float(np.stack([
                    array(r,width,"true_swap","shuffled_strict_terms") for r in selected]).mean())/(32*8)
                answer = {field:float(np.mean([r["by_width"][str(width)]["native_original"]["answer"][field] for r in selected]))
                          for field in ("equality_accuracy","equality_strict","equality_nll","first_accuracy","first_strict","first_nll")}
                average[a][o] = {"second_block_equality_strict_reversal_percent":paired_controls,
                                 "unchanged_native_answer_scores":answer}
    return {"development_only":True,"bootstrap":{"draws":DRAWS,"seed":DRAW_SEED,"components":12,"models":60,
                                                 "fixed_families":4,"fixed_seed_pairs":5},
            "primary_width":48,"by_width":results}

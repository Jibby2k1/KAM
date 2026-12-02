"""Exact mechanism count and paired whole-component bootstrap summaries."""
import numpy as np

from midpoint_e455 import classify_limits, need, rank_group_logits


SEED=455091
DRAWS=20_000
PAIRED=('strict_exclusive','joint5','macro_complete5')
FAILURES=('direction_wrong','direction_tied','imbalance_original_zero','imbalance_original_negative')


def interval(delta,component,fit):
    need(delta.ndim==2 and delta.shape[0] in (1,5) and np.isfinite(delta).all(),
         'e455-singleton-and-five-fit-common-draw-scope')
    by_document=component @ delta.T
    fixed=by_document.mean(axis=1)
    out={'point_difference':float(delta.mean()),'paired_component_95':np.quantile(fixed,[.025,.975]).tolist(),
         'crossed_component_and_fit_seed_95':None,'per_fit_averages':None}
    if delta.shape[0]==5:
        crossed=(by_document*fit).sum(axis=1)
        out.update(crossed_component_and_fit_seed_95=np.quantile(crossed,[.025,.975]).tolist(),
                   per_fit_averages=delta.mean(axis=1).tolist())
    return out


def method_info(orig,mid,cases,margin,mitigated,indices,seeds):
    select=lambda w:w[indices]
    raw_means={k:float(select(v).mean()) for k,v in orig.items()}
    mid_means={k:float(select(v).mean()) for k,v in mid.items()}
    counters={k:int(select(v).sum()) for k,v in cases.items()}
    counters['any_original_cross_exclusive_tie']=int(select(orig['exact_any_cross_exclusive_tie']).sum())
    failures=sum(counters[k] for k in FAILURES)
    n=select(cases['original_strict']).size
    need(failures==n-counters['original_strict'],'e455-disjoint-mechanism-denominator-check')
    raw_quant=np.quantile(select(margin),[.05,.50,.95]).tolist()
    mid_quant=np.quantile(select(mitigated),[.05,.50,.95]).tolist()
    rows=[]
    for i,seed in zip(indices,seeds,strict=True):
        counters_seed={k:int(v[i].sum()) for k,v in cases.items()}
        counters_seed['any_original_cross_exclusive_tie']=int(orig['exact_any_cross_exclusive_tie'][i].sum())
        rows.append({'seed':seed,'case_counts':counters_seed,
                     'original':{k:float(orig[k][i].mean()) for k in PAIRED},
                     'midpoint':{k:float(mid[k][i].mean()) for k in PAIRED}})
    return {'scored_component_fit_trials':n,'original_strict_failures':failures,'case_counts':counters,
            'case_fraction_of_all_trials':{k:v/n for k,v in counters.items()},
            'failure_partition_fraction_of_original_failures':{k:counters[k]/failures if failures else None for k in FAILURES},
            'original_macro_metrics':raw_means,'midpoint_macro_metrics':mid_means,
            'original_limiting_logit_margin_p05_p50_p95':raw_quant,'midpoint_limiting_logit_margin_p05_p50_p95':mid_quant,
            'per_method_state':rows}


def subset(raw,mid,classes,margin,mitigated,keep,reps,arms,draws,seed):
    counts=int(keep.sum())
    if counts==0:
        return None
    rng=np.random.Generator(np.random.PCG64(seed))
    components=rng.multinomial(counts,np.full(counts,1./counts),size=draws)/counts
    seed_draw=rng.multinomial(5,np.full(5,.2),size=draws)/5.
    original={m:w[:,keep] for m,w in raw.items()}
    corrected={m:w[:,keep] for m,w in mid.items()}
    cases={m:w[:,keep] for m,w in classes.items()}
    methods={name:method_info(original,corrected,cases,margin[:,keep],mitigated[:,keep],idx,[arms[i]['seed'] for i in idx])
             for name,idx in reps.items()}
    within={name:{m:interval((corrected[m]-original[m])[idx],components,seed_draw) for m in PAIRED}
            for name,idx in reps.items()}
    paired={}
    for other,names in (('hybrid',PAIRED),('permuted',('strict_exclusive',))):
        left,right=reps['true'],reps[other]
        report={}
        for m in names:
            before=original[m][left]-original[m][right]
            after=corrected[m][left]-corrected[m][right]
            report[m]={'original':interval(before,components,seed_draw),'midpoint':interval(after,components,seed_draw),
                       'change_after_midpoint':interval(after-before,components,seed_draw)}
        paired['true_minus_'+other]=report
    return {'components':counts,'original_endpoints':2*counts,'method_metrics':methods,
            'paired_midpoint_minus_original_by_method':within,'paired_comparator_contrasts':paired}


def summarize(rating,order,groups,supports,widths,unions,modules,*,draws=DRAWS,seed=SEED):
    c,rank,owner=modules
    a=c.grade0
    x,u=a.vectors(rating,supports)
    normalized=rank_group_logits(groups,rating.offsets)
    rating2=a.Rated({},normalized,order,rating.offsets)
    y,u2=a.vectors(rating2,supports)
    cls,raw,mid=classify_limits(rating.scores,rating.offsets,supports)
    need(np.array_equal(u,u2) and np.array_equal(u,unions) and np.array_equal(x['strict_exclusive'],cls['original_strict'])
         and np.array_equal(y['strict_exclusive'],cls['midpoint_strict']),
         'e455-railed-rank-strict-and-exact-bottleneck-replay')
    arms=rating.rank['arms']
    reps={key:[i for i,item in enumerate(arms) if item['arm']==key] for key in c.fit0.PLAIN+c.fit0.FITTED}
    query_blind=reps['query_blind']
    need(not np.any(cls['midpoint_strict'][query_blind]) and np.all(cls['direction_tied'][query_blind]==1)
         and not np.any(raw>mid),'e455-no-strict-loss-and-query-blind-zero-direction')
    masks={'all_components':np.ones(len(unions),dtype=bool),'shared_support_union_at_most_5':unions<=5,
           'shared_support_union_above_5':unions>5,'both_endpoint_support_arities_fit_at_5':np.all(widths<=5,axis=1),
           'some_endpoint_support_arity_above_5':np.any(widths>5,axis=1)}
    fits={}
    for name,keep in masks.items():
        fits[name]={'source_feasibility':owner.describe(widths[keep],unions[keep]),
                    'scores':subset(x,y,cls,raw,mid,keep,reps,arms,draws,seed)}
    return {'draws':draws,'pcg64_seed':seed,'no_original_strict_success_lost':True,
            'query_blind_all_exact_directional_ties':True,'source_stratum_results':fits}

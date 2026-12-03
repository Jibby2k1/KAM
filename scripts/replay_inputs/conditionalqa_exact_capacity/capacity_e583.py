"""Numerical proposals with exact, whole-inventory score and rank certificates."""
from dataclasses import dataclass
from fractions import Fraction
import math
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg


DENSE = 6144
MAX_ROWS = 30_000
MAX_WIDTH = 1200
MAX_OCCURRENCES = 500_000
SOLVE_SEC = 140
EXACT_SEC = 180
FACTOR_SEC = 120
RAW_OBSTRUCTION_SEC = 30
RANKS = (64,16)
METRICS = ('direction','raw_strict','both_complete_at_5','raw_strict_and_both_complete_at_5')


def need(ok, reason):
    if not ok:
        raise ValueError('e583-'+reason)


@dataclass(frozen=True)
class Twin:
    queries: np.ndarray
    keys: np.ndarray
    support: tuple


def panels(twins, exact, raw):
    need(0<len(twins)<=401, 'bounded_twin_bank_count')
    d=twins[0].queries.shape[-1]
    need(0<d<=384 and all(1<=len(t.keys)<=MAX_WIDTH for t in twins), 'bounded_width')
    nocc=2*sum(len(t.keys) for t in twins)
    need(nocc <= MAX_OCCURRENCES,'bounded_original_candidate_occurrences')
    n=2*sum(len(set(t.support[0])^set(t.support[1])) for t in twins)
    need(0<n<=MAX_ROWS,'bounded_original_raw_constraints')
    directed=exact.constraints(twins)
    groups, keys, signs, sources, parts=[],[],[],[],[]
    banks, supports, exclusive=[],[],[]
    for g,t in enumerate(twins):
        support=tuple(tuple(sorted(a)) for a in t.support)
        a,b=map(set,support)
        left,right=tuple(sorted(a-b)),tuple(sorted(b-a))
        sub=t.keys[list(left+right)]
        sign=np.array([1]*len(left)+[-1]*len(right),np.int8)
        for j in range(2):
            groups.append(np.full(len(sub),2*g+j,np.int64))
            keys.append(sub)
            signs.append(sign if j==0 else -sign)
            sources.append(t.queries[j])
            parts.append(len(sub))
        banks.append(t.keys)
        supports.append(support)
        exclusive.append((left,right))
    starts=np.r_[0,np.cumsum(parts,dtype=np.int64)]
    rp=raw.RawPanel(np.stack(sources),np.concatenate(keys),np.concatenate(groups),starts,np.concatenate(signs),d,
                    tuple(banks),tuple(supports),tuple(exclusive))
    need(directed.m*2==rp.m==n and all(np.array_equal(directed.source_keys[a:b],rp.source_keys[2*a:2*a+b-a])
                                      for a,b in zip(directed.starts[:-1],directed.starts[1:],strict=True)),
         'signed_raw_source_constraint_identity')
    return directed,rp,nocc


def dedup(p, dense, exact, deadline):
    # This is E510's within-threshold same-sign dedup, with the prospective 30k matrix-free cap.
    keep, widths = [], []
    for a,b in zip(p.starts[:-1],p.starts[1:],strict=True):
        exact.live(deadline)
        seen=set()
        start=len(keep)
        for i in range(a,b):
            signature=(int(p.signs[i]),dense.float32_identity(p.source_keys[i]))
            if signature not in seen:
                seen.add(signature)
                keep.append(i)
        widths.append(len(keep)-start)
    starts=np.r_[0,np.cumsum(widths,dtype=np.int64)]
    keep=np.asarray(keep,np.int64)
    g=p.groups[keep]
    need(all(w>=2 for w in widths) and len(keep)<=p.m<=MAX_ROWS and
         np.array_equal(g,np.repeat(np.arange(len(widths)),widths)), 'grouped_same_sign_dedup')
    return dense.ReducedPanel(p.q,p.source_keys[keep],g,starts,p.signs[keep])


def proposal(panel, dense, exact, deadline, dense_limit=DENSE):
    if panel.m <= dense_limit:
        w,rows=dense.dense_proposal(panel,deadline)
        return w,{'method':'dense_ridge_gram','report':rows}
    p=dedup(panel,dense,exact,deadline)
    op=exact.Operator(p,0,deadline)
    a=LinearOperator((p.m,p.m),matvec=lambda u:op(u)+dense.RIDGE*u,dtype=np.float64)
    m=LinearOperator((p.m,p.m),matvec=lambda u:u/(op.diag+dense.RIDGE),dtype=np.float64)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        al,status=cg(a,op.offset,x0=np.zeros(p.m),rtol=2.**-32,atol=0.,maxiter=192,M=m)
    exact.live(deadline)
    w,t=op.restore(al)
    good=bool(np.isfinite(w).all() and np.isfinite(t).all() and np.isfinite(al).all())
    stats={'method':'matrix_free_same_ridge_gram','status':'finite_numerical_proposal' if good else 'nonfinite_proposal',
           'unique_signed_rows_with_boundary':p.m,'original_rows':panel.m,'cg_status':int(status),'matvec_calls':op.matvec_calls}
    if good:
        stats['floating_max_unit_constraint_deficit']=op.unit_margin_deficit(w,t)
        rr=float(np.linalg.norm(a@al-op.offset))/max(1.,float(np.linalg.norm(op.offset)))
        if math.isfinite(rr):
            stats['factored_relative_regularized_residual']=rr
        else:
            return None,{**stats,'status':'nonfinite_diagnostics'}
    return w if good else None,stats


def exact_candidate(panel,wire,exact,raw,deadline):
    w,wden,_=wire
    q,qden=exact.exact_rows(panel.source_queries)
    effective=w.copy()
    for j in range(panel.dims):
        effective[j,j]+=wden
    z=exact.exact_matmul(q,effective,deadline)
    counts=dict.fromkeys(METRICS,0)
    direction_ties,raw_tie_endpoints,complete_eligible=0,0,0
    endpoints_complete,union_eligible,score_tied_endpoints=0,0,0
    direction_floor,raw_floor=None,None
    for i,(bank,(a,b),(sa,sb)) in enumerate(zip(panel.banks,panel.exclusive,panel.supports,strict=True)):
        exact.live(deadline)
        k,kden=exact.exact_rows(bank)
        denom=qden*kden*wden
        first,second=(raw.score_bank(z[row],k) for row in (2*i,2*i+1))
        need(len(first)==len(second)==len(bank),'exact_scored_every_bank_occurrence')
        da=min(first[j]-second[j] for j in a)-max(first[j]-second[j] for j in b)
        ga=min(first[j] for j in a)-max(first[j] for j in b)
        gb=min(second[j] for j in b)-max(second[j] for j in a)
        ea,_,ca=raw.rank_and_grade(first,a,b,sa)
        eb,_,cb=raw.rank_and_grade(second,b,a,sb)
        need(ea==(ga>0) and eb==(gb>0) and da>=ga+gb and (not (ea and eb) or da>0),
             'exact_both_raw_bounds_imply_direction')
        direction_ties+=da==0
        raw_tie_endpoints+=int(ga==0)+int(gb==0)
        score_tied_endpoints+=int(len(set(first))!=len(first))+int(len(set(second))!=len(second))
        complete_eligible+=max(len(sa),len(sb))<=5
        union_eligible+=len(set(sa)|set(sb))<=5
        endpoints_complete+=int(ca)+int(cb)
        values=(da>0,ea and eb,ca and cb,ea and eb and ca and cb)
        for name,flag in zip(counts,values,strict=True):
            counts[name]+=flag
        a_floor,b_floor=Fraction(da,denom),Fraction(min(ga,gb),denom)
        direction_floor=a_floor if direction_floor is None else min(direction_floor,a_floor)
        raw_floor=b_floor if raw_floor is None else min(raw_floor,b_floor)
    exact.live(deadline)
    pairs=len(panel.banks)
    need(counts['raw_strict']<=counts['direction']<=pairs and counts['both_complete_at_5']<=complete_eligible<=pairs and
         counts['raw_strict_and_both_complete_at_5']<=min(counts['raw_strict'],counts['both_complete_at_5']),
         'exact_certificate_denominator_and_subset_checks')
    return {'pairs':pairs,'endpoints':2*pairs,'positive_counts':counts,'exact_direction_zero_pairs':direction_ties,
            'certifies_all_pairs':{metric:count==pairs for metric,count in counts.items()},
            'exact_raw_zero_margin_endpoints':raw_tie_endpoints,'exact_any_inventory_tie_endpoints':score_tied_endpoints,
            'exact_direction_minimum_gap':str(direction_floor),'exact_raw_minimum_gap':str(raw_floor),
            'endpoint_complete_at_5':endpoints_complete,'both_support_sets_fit_at_5':complete_eligible,
            'single_inventory_union_fits_at_5':union_eligible,'original_tie_ordinal_preserved':True}


def elementary_direction(twins):
    equal_q,equal_keys,intrinsic=0,0,0
    for t in twins:
        a,b=map(set,t.support)
        tie_q=np.array_equal(t.queries[0],t.queries[1])
        left,right=sorted(a-b),sorted(b-a)
        # Exact binary32 identity modulo signed zero. No score tolerance.
        l=t.keys[left].copy()
        r=t.keys[right].copy()
        l[l==0]=0
        r[r==0]=0
        tie_k=bool({a.tobytes() for a in l}&{a.tobytes() for a in r})
        equal_q+=tie_q
        equal_keys+=tie_k
        intrinsic+=tie_q or tie_k
    return {'identical_query_pairs':equal_q,'opposing_equal_key_pairs':equal_keys,'known_intrinsic_direction_pairs':intrinsic,
            'exact_upper_bound_for_any_shared_direction_matrix':len(twins)-intrinsic}


def cert_or_stop(candidate,p,exact,raw,stop,rank=None):
    if candidate is None:
        return {'status':'unresolved_missing_numerical_proposal'}
    try:
        raw_wire=exact.residual_wire(candidate) if rank is None else exact.rank_wire(*candidate,rank,stop)
        evaluated=exact_candidate(p,raw_wire,exact,raw,stop)
        return {'status':'exact_full_roster_certificate',**evaluated}
    except exact.Budget:
        return {'status':'unresolved_exact_certificate_clock'}
    except ValueError as problem:
        if str(problem)!='e501-bounded-fp64-to-exact-int64-quantization':
            raise
        return {'status':'unresolved_fixed_dyadic_range'}


def baseline_gap(certificate,frozen,pairs):
    if certificate['status']!='exact_full_roster_certificate':
        return None
    result={}
    for name,count in certificate['positive_counts'].items():
        best=max(frozen[arm][name] for arm in frozen)
        delta=Fraction(count-best,pairs)
        result[name]={'best_frozen_count':best,'certified_count':count,'delta_exact':[delta.numerator,delta.denominator],
                      'meets_registered_gap':Fraction(count,pairs)>=Fraction(9,10) and delta>=Fraction(1,5)}
    return result


def run(twins, frozen, libraries, *, dense_limit=DENSE, include_factors=True):
    exact,raw,dense=libraries
    start=perf_counter()
    d,r,nocc=panels(twins,exact,raw)
    n=len(twins)
    expect=elementary_direction(twins)
    out={'pairs':n,'endpoints':2*n,'candidate_occurrences':nocc,'direction_constraints':d.m,'raw_constraints':r.m,
         'exact_direction_obstruction':expect,'quantization_fractional_bits':exact.BITS,
         'dense_gram_original_row_cap':DENSE,'hard_per_proposal_original_row_cap':MAX_ROWS,'proposals':{}}
    try:
        complications=2*sum(len(a)*len(b) for a,b in r.exclusive)
        same=dense.obstruction(r,perf_counter()+RAW_OBSTRUCTION_SEC) if complications<=dense.COMPARISON_LIMIT else {
            'status':'raw_obstruction_comparison_cap_unresolved'}
    except exact.Budget:
        same={'status':'raw_obstruction_elapsed_unresolved'}
    out['exact_raw_obstruction']=same
    full={}
    for name,p in (('paired_direction',d),('raw_endpoint',r)):
        before=perf_counter()
        try:
            w,meta=proposal(p,dense,exact,before+SOLVE_SEC,dense_limit)
        except exact.Budget:
            w,meta=None,{'status':'numerical_clock_unresolved'}
        full[name]=w
        out['proposals'][name]={'search':meta,'search_elapsed_s':perf_counter()-before}
    stop=perf_counter()+EXACT_SEC
    for name,matrix in full.items():
        cert=cert_or_stop(matrix,r,exact,raw,stop)
        out['proposals'][name]['full']=cert
        out['proposals'][name]['prospective_gap']=baseline_gap(cert,frozen,n)
        if cert['status']=='exact_full_roster_certificate':
            v=cert['positive_counts']
            need(v['direction']<=expect['exact_upper_bound_for_any_shared_direction_matrix'] and
                 v['raw_strict']<=same.get('exact_upper_bound_on_jointly_strict_whole_pairs',n),
                 'exact_positive_and_negative_certificates_consistent')
        out['proposals'][name]['truncations']={}
    if include_factors:
        stop=perf_counter()+FACTOR_SEC
        for name,matrix in full.items():
            sink=out['proposals'][name]['truncations']
            possible=[rank for rank in RANKS if rank<=r.dims]
            if matrix is None or not possible:
                continue
            try:
                exact.live(stop)
                bases=np.linalg.svd(matrix,full_matrices=False)
            except (exact.Budget,np.linalg.LinAlgError):
                sink['status']='optional_svd_unavailable'
                continue
            for rank in possible:
                sink[str(rank)]=cert_or_stop(bases,r,exact,raw,stop,rank)
    out['fixed_source_analysis_elapsed_s']=perf_counter()-start
    return out

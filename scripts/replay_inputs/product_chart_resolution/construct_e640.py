"""Numerical rank-six proposal and independent exact-real, represented-factor certificates."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cmp_to_key
import math
import resource
import sys
from time import monotonic

import numpy as np

import interval_e620 as iv
import outward as out


RHO = float.fromhex("0x1.0e05fc00e1274p-6")
SLACK = 1.0 - 2.0**-19
RMS_NEAR_ZERO = Fraction(1, 2**20)
SPREAD_NEAR_ZERO = Fraction(1, 2**18)
OFFBANK_MIN = Fraction(9, 10)
SCALE = 20
FALLBACK = 2048
WALL = 900
MEMORY = 4 * 1024**3


class Stop(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise Stop("e640-" + reason)


def memory_peak():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == 'darwin' else 1024)


def guard(deadline):
    need(monotonic() < deadline and memory_peak() < MEMORY, "typed-cpu-memory-or-wall-budget-stop")


def verify_geometry(query, banks):
    need(type(query) is np.ndarray and query.ndim == 2 and query.dtype.str == '<f8'
         and type(banks) is tuple and 2*len(banks)==len(query) and len(banks)>0, "complete-ordered-fit-occurrence-geometry")
    tiny=np.nextafter(np.float64(0),np.float64(1))
    need(np.finfo(np.float64).nmant==52 and 0<tiny<np.finfo(np.float64).tiny and tiny+tiny>tiny,
         "gradual-ieee-binary64-underflow")
    for frame in (query,*banks):
        need(type(frame) is np.ndarray and frame.ndim==2 and frame.shape[1]==query.shape[1]
             and frame.dtype.str=='<f8' and len(frame)>=2 and np.isfinite(frame).all()
             and np.array_equal(frame,frame.astype('<f4').astype('<f8')),
             "finite-exact-original-fp32-coordinate-roundtrip")


def row_plan(banks, dimension, rank):
    need(type(rank) is int and 0<rank<=dimension and dimension-rank<=2*len(banks), "fixed-annihilator-dimensions")
    costs=tuple(min(len(bank)-1,dimension) for bank in banks for _ in range(2))
    order=sorted(range(len(costs)),key=lambda i:(-costs[i],i))
    keep_wide=dimension-rank
    removed=tuple(order[:keep_wide])
    retained=tuple(sorted(order[keep_wide:]))
    constraints=sum(costs[i] for i in retained)
    raw_rows=sum(len(banks[i//2])-1 for i in retained)
    need(raw_rows==constraints and raw_rows<rank*dimension, "all-retained-reference-differences-fit-registered-cap")
    return removed,retained,raw_rows


def canonical_columns(q):
    maximum=np.argmax(abs(q),axis=0)
    factors=np.where(q[maximum,np.arange(q.shape[1])] < 0.0,-1.0,1.0)
    return np.ascontiguousarray(q*factors,dtype='<f8')


def complete_orthogonal(rows):
    if rows.shape[1]==0:
        return np.eye(rows.shape[0],dtype='<f8')
    found,_=np.linalg.qr(rows,mode='complete')
    need(found.shape==(rows.shape[0],rows.shape[0]) and np.isfinite(found).all(), "finite-complete-householder-proposal")
    return found


def proposal(query,banks,rank,deadline):
    dimension=query.shape[1]
    removed,retained,equations=row_plan(banks,dimension,rank)
    guard(deadline)
    orth=complete_orthogonal(query[np.array(removed,dtype=np.int64)].T)
    left=canonical_columns(orth[:,-rank:])
    del orth
    query_map=query@left
    main=np.empty((equations,rank*dimension),dtype='<f8')
    offset=0
    for i in retained:
        guard(deadline)
        bank=banks[i//2]
        count=len(bank)-1
        delta=bank[1:]-bank[0]
        main[offset:offset+count]=np.einsum('i,jk->jik',query_map[i],delta).reshape(count,rank*dimension)
        offset+=count
    need(offset==equations and np.isfinite(main).all(), "complete-frozen-reference-difference-proposal")
    q=complete_orthogonal(main.T)
    guard(deadline)
    last=canonical_columns(q[:,-1:]).reshape(rank,dimension)
    need(np.any(left) and np.any(last), "nonzero-fixed-factor-proposal")
    return left,last,{'rank_upper':rank,'annihilator_endpoints':len(removed),'remaining_endpoints':len(retained),
                      'explicit_constraint_rows':equations,'coefficient_columns':rank*dimension,
                      'theorem_kernel_lower_bound_in_fixed_left_family':rank*dimension-equations}


@dataclass(frozen=True)
class Projection:
    q: tuple
    banks: tuple
    moment_energy: tuple


def factor_projection(query,banks,left,right,deadline):
    d=query.shape[1]
    need(type(left) is np.ndarray and type(right) is np.ndarray and left.dtype.str==right.dtype.str=='<f8'
         and left.ndim==right.ndim==2 and left.shape[0]==d and right.shape==(left.shape[1],d)
         and 0<left.shape[1]<=d and np.isfinite(left).all() and np.isfinite(right).all(), "exact-finite-stored-binary64-factor-shapes")
    qmap=iv.matmul(iv.point(query),iv.point(left))
    covariance_q=out.positive_scale(iv.matmul(iv.transpose(qmap),qmap,tight=True),len(query))
    running=iv.point(np.zeros((left.shape[1],left.shape[1]),dtype='<f8'))
    key_maps=[]
    for bank in banks:
        guard(deadline)
        key=iv.matmul(iv.point(bank),iv.point(right.T))
        key_maps.append(key)
        centered=iv.centered(key,0)
        contribution=out.positive_scale(iv.scale(iv.matmul(iv.transpose(centered),centered,tight=True),2.),len(bank)-1)
        running=out.plus(running,contribution)
    weighted=out.positive_scale(running,len(banks))
    quadratic=iv.reduce_all(out.multiply(covariance_q,weighted))
    return Projection(qmap,tuple(key_maps),iv.finite(quadratic))


def rms_bound(energy):
    need(energy[1]>=0 and energy[0]<=energy[1], "consistent-finite-nonnegative-score-energy")
    return iv.sqrt_interval(energy)


def record(interval):
    return {"lower":float(interval[0]),"upper":float(interval[1])}



class DyadicVector:
    def __init__(self, values):
        fractions=[float(x).as_integer_ratio() for x in values]
        power=max(den.bit_length()-1 for _,den in fractions)
        self.denominator_power=power
        self.words=tuple(numerator<<(power-(den.bit_length()-1)) for numerator,den in fractions)

    def dot(self, other):
        numerator=sum(a*b for a,b in zip(self.words,other.words,strict=True))
        return Fraction(numerator,1<<(self.denominator_power+other.denominator_power))


class ExactScores:
    """Independent integer dyadic dot products, evaluated only for ambiguous ranks and one witness."""
    def __init__(self,query,banks,left,right):
        self.query,self.banks=query,banks
        self.left=tuple(DyadicVector(col) for col in left.T)
        self.right=tuple(DyadicVector(row) for row in right)
        self.q_cache,self.k_cache,self.score_cache={},{},{}

    def get(self,query_index,bank_index,slot,*,witness=False):
        cache_key=(query_index,bank_index,slot)
        if cache_key in self.score_cache:
            return self.score_cache[cache_key]
        need(witness or len(self.score_cache)<FALLBACK,"exact-dyadic-rank-fallback-budget")
        if query_index not in self.q_cache:
            raw=DyadicVector(self.query[query_index])
            self.q_cache[query_index]=(raw,tuple(raw.dot(col) for col in self.left))
        key_slot=(bank_index,slot)
        if key_slot not in self.k_cache:
            raw=DyadicVector(self.banks[bank_index][slot])
            self.k_cache[key_slot]=(raw,tuple(row.dot(raw) for row in self.right))
        q,ql=self.q_cache[query_index]
        k,ck=self.k_cache[key_slot]
        answer=q.dot(k),sum((x*y for x,y in zip(ql,ck,strict=True)),Fraction(0))
        self.score_cache[cache_key]=answer
        return answer


def score_order(bounds, keys, exact, query_id, bank_index, edited):
    def compare(i,j):
        if bounds[0][i]>bounds[1][j]:
            return -1
        if bounds[1][i]<bounds[0][j]:
            return 1
        if np.array_equal(keys[i],keys[j]):
            return 0
        base_i,delta_i=exact.get(query_id,bank_index,i)
        base_j,delta_j=exact.get(query_id,bank_index,j)
        x=base_i+delta_i if edited else base_i
        y=base_j+delta_j if edited else base_j
        need(Fraction(float(bounds[0][i]))<=x<=Fraction(float(bounds[1][i])) and
             Fraction(float(bounds[0][j]))<=y<=Fraction(float(bounds[1][j])), "dyadic-order-replay-enclosed-by-directed-certificate")
        return (-1 if x>y else 1 if x<y else 0)
    sequence=tuple(sorted(range(len(keys)),key=cmp_to_key(compare)))
    groups=np.empty(len(keys),dtype=np.int64)
    current=0
    groups[sequence[0]]=current
    for i,j in zip(sequence[:-1], sequence[1:],strict=True):
        order=compare(i,j)
        need(order==-1 or (order==0 and i<j), "source-ordinal-tie-and-strict-sort-certificate")
        current+=order==-1
        groups[j]=current
    return sequence,groups


def compare_orders(stock,edited,keys,exact,query_id,bank_index):
    before,a=score_order(stock,keys,exact,query_id,bank_index,False)
    after,b=score_order(edited,keys,exact,query_id,bank_index,True)
    pair=np.triu_indices(len(keys),k=1)
    a0=a[pair[0]]-a[pair[1]]
    a1=b[pair[0]]-b[pair[1]]
    positive=a0!=0
    after_positive=a1!=0
    return {'endpoint_full_stable_ranks_unchanged':int(before==after),
            'endpoint_top5_rank_lists_unchanged':int(before[:5]==after[:5]),
            'endpoint_top25_rank_lists_unchanged':int(before[:25]==after[:25]),
            'endpoint_top5_slot_sets_unchanged':int(set(before[:5])==set(after[:5])),
            'evaluated_unordered_comparisons':len(a0), 'baseline_exact_ties':int((~positive).sum()),
            'strict_reversals':int(((a0>0)&(a1<0) | (a0<0)&(a1>0)).sum()),
            'new_ties':int((positive&~after_positive).sum()), 'broken_ties':int((~positive&after_positive).sum())}


def verified_geometry_outputs(query,banks,left,right,projected,deadline):
    exact=ExactScores(query,banks,left,right)
    product_sum=iv.point(0.)
    joint_sum=iv.point(0.)
    max_spread=0.
    widest_verified=None
    rank_totals=Counter()
    for number, (bank, keys) in enumerate(zip(banks,projected.banks,strict=True)):
        guard(deadline)
        # Independent variance path: center complete real score grids, never the moment factors.
        grid=iv.matmul(projected.q,iv.transpose(keys),tight=True)
        centered=iv.centered(grid,1)
        all_displacement=out.positive_scale(iv.scale(iv.reduce_all(out.square(centered)),2.),len(bank)-1)
        product_sum=out.plus(product_sum,all_displacement)
        at=slice(2*number,2*number+2)
        exact_joint=iv.index(grid,at)
        joint_centered=iv.centered(exact_joint,1)
        here=out.positive_scale(iv.scale(iv.reduce_all(out.square(joint_centered)),2.),len(bank)-1)
        joint_sum=out.plus(joint_sum,here)
        upper=float(np.max(out.upper(exact_joint[1].max(axis=1)-exact_joint[0].min(axis=1))))
        max_spread=max(max_spread,upper)
        stock=iv.matmul(iv.point(query[at]),iv.point(bank.T))
        edited=out.plus(stock,exact_joint)
        for side in range(2):
            rank_totals.update(compare_orders(iv.index(stock,side),iv.index(edited,side),bank,exact,2*number+side,number))
        # The extremal low and high interval endpoints give a certified off-bank lower score gap.
        # The benchmark's own-bank rows are excluded before selecting. Source-order ties do not cycle.
        q_indices=np.arange(len(query))
        high=np.argmax(grid[0],axis=1)
        low=np.argmin(grid[1],axis=1)
        gaps=out.lower(grid[0][q_indices,high]-grid[1][q_indices,low])
        gaps[at]=-np.inf
        i=int(np.argmax(gaps))
        value=float(gaps[i])
        if widest_verified is None or value>widest_verified[0]:
            upper=float(out.upper(grid[1][i,high[i]]-grid[0][i,low[i]]))
            widest_verified=value,number,i,int(high[i]),int(low[i]),upper
    product=out.positive_scale(product_sum,len(query)*len(banks))
    joint=out.positive_scale(joint_sum,len(query))
    lo,b,i,j,k,hi=widest_verified
    need(b!=i//2 and j!=k and lo>0,"positive-independent-offbank-certificate")
    q_exact=ExactScores(query,banks,left,right)
    witness=q_exact.get(i,b,j,witness=True)[1]-q_exact.get(i,b,k,witness=True)[1]
    need(Fraction(lo)<=witness<=Fraction(hi), "independent-exact-dyadic-offbank-certificate-enclosed")
    need(sum(rank_totals[key] for key in ('new_ties','broken_ties','strict_reversals'))<=rank_totals['evaluated_unordered_comparisons'],
         "exact-rank-transition-partition")
    rank_totals['exact_dyadic_fallback_endpoints_slots']=len(exact.score_cache)
    rank_totals['all_originally_strict_comparisons_preserved']=not (rank_totals['strict_reversals'] or rank_totals['new_ties'])
    return product,joint,max_spread,rank_totals,abs(witness)


def certify(query,banks,left,right,projected,deadline,*,rho=RHO):
    direct,joint,max_spread,ranks,offbank=verified_geometry_outputs(query,banks,left,right,projected,deadline)
    moment=rms_bound(projected.moment_energy)
    cartesian=rms_bound(direct)
    product=(max(moment[0],cartesian[0]),min(moment[1],cartesian[1]))
    need(product[0]<=product[1], "independent-cartesian-and-moment-rms-agree")
    joint_rms=rms_bound(joint)
    rhoq=Fraction(rho)
    gates={
        'matched_exact_product_rms':Fraction(999,1000)*rhoq<=Fraction(product[0])<=Fraction(product[1])<=rhoq,
        'near_zero_exact_joint_rms':Fraction(joint_rms[1])<=RMS_NEAR_ZERO*rhoq,
        'near_zero_exact_max_samebank_spread':Fraction(max_spread)<=SPREAD_NEAR_ZERO*rhoq,
        'positive_magnitude_offbank_dyad':offbank>=OFFBANK_MIN*rhoq,
    }
    bin_label = ('at_least_4rho' if offbank>=4*rhoq else '2rho_to_4rho' if offbank>=2*rhoq else
                 'rho_to_2rho' if offbank>=rhoq else '0p9rho_to_rho' if offbank>=OFFBANK_MIN*rhoq else 'below_0p9rho')
    metrics={'product_rms_moment_enclosure':record(moment),'product_rms_independent_cartesian_enclosure':record(cartesian),
             'product_rms_intersected_enclosure':record(product),'joint_rms_enclosure':record(joint_rms),
             'max_samebank_raw_residual_spread_upper':max_spread,
             'softmax_max_log_probability_shift_upper':float(out.upper(SCALE*max_spread)),
             'softmax_max_total_variation_upper':float(out.upper((SCALE/4)*max_spread)),
             'fixed_rank_transition_census':dict(ranks),'offbank_certified_effect_bin':bin_label,
             'complete_offbank_scan_and_exact_selected_dyad_replay':True,
             'offbank_minimum_registered_in_rho':'9/10','proof_scope':'exact-real product of stored binary64 factors',
             'quantitative_gates':gates,'admitted':all(gates.values())}
    return metrics


def constructive_replay(query,banks,deadline,*,rank=6,rho=RHO):
    verify_geometry(query,banks)
    need(type(rho) is float and math.isfinite(rho) and rho>0,"registered-positive-executable-product-radius")
    left,raw,geometry=proposal(query,banks,rank,deadline)
    start=factor_projection(query,banks,left,raw,deadline)
    base=rms_bound(start.moment_energy)
    need(base[0]>0 and base[1]>0,"positive-unscaled-product-rms-certified")
    scalar=SLACK*rho/base[1]
    need(math.isfinite(scalar) and scalar>0,"finite-right-factor-radius-calibration")
    right=np.ascontiguousarray(raw*scalar,dtype='<f8')
    final=factor_projection(query,banks,left,right,deadline)
    projected_rms=rms_bound(final.moment_energy)
    reduced=False
    if projected_rms[1]>rho:
        factor=SLACK*rho/projected_rms[1]
        need(0<factor<1,"fixed-downward-only-radius-adjustment")
        right=np.ascontiguousarray(right*factor,dtype='<f8')
        final=factor_projection(query,banks,left,right,deadline)
        reduced=True
    report=certify(query,banks,left,right,final,deadline,rho=rho)
    report.update({'dimension_certificate':geometry,'fit_components':len(banks),'endpoint_occurrences':len(query),
                   'complete_bank_rows':sum(map(len,banks)),'rho_hex':rho.hex(),
                   'unscaled_proposal_rms_enclosure':record(base),'downward_rounding_repair_used':reduced,
                   'stored_factor_shapes':[list(left.shape),list(right.shape)],'float_dtype':'<f8'})
    guard(deadline)
    return (left,right) if report['admitted'] else None, report

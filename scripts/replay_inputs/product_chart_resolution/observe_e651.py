"""Fixed fit-null score chart and exact represented observation certificates."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

import numpy as np
from scipy import linalg

import construct_e640 as e640
import interval_e620 as iv
import outward as out


STUDY = 'kam-e651-fit-joint-cross-observations-v1'
PROTOCOL = '499f8964bc93c2f331aa35198f7d3feb61a4d0921e8ebc78bd4e4390de86e88a'
E640_STAGE = '2cde4bb81ef3251ef300ad5f55d6560cacedc6259f2b7c4cafc0907b9a77bd86'
DOMAIN = 'kam-e651-cross-bank-cycle-v1'
RANK, WIDTH = 6, 60
REL_TOL = 2.0**-30
BLOCK = 256
WALL, MEMORY = e640.WALL, e640.MEMORY


class Stop(ValueError):
    """Count-only fail-closed source, geometry or arithmetic condition."""


def need(ok, code):
    if not ok:
        raise Stop('e651-'+code)


@dataclass(frozen=True)
class Chart:
    left: np.ndarray
    coefficients: np.ndarray
    dimensions: dict


@dataclass(frozen=True)
class Rows:
    query: np.ndarray
    bank: np.ndarray
    anchor: np.ndarray
    slot: np.ndarray

    def select(self, taking):
        return Rows(self.query[taking],self.bank[taking],self.anchor[taking],self.slot[taking])

    def __len__(self):
        return len(self.query)


def proposal_chart(query, banks, rank, width, deadline):
    d = query.shape[1]
    removed,retained,equations = e640.row_plan(banks,d,rank)
    coefficients = rank*d
    need(0 < width <= coefficients-equations, 'fixed-chart-width-fits-ideal-null-dimension')
    e640.guard(deadline)
    left_q = e640.complete_orthogonal(query[np.asarray(removed,dtype=np.int64)].T)
    left = e640.canonical_columns(left_q[:,-rank:])
    del left_q
    qmap = query @ left
    design = np.empty((equations,coefficients),dtype='<f8')
    pointer = 0
    for i in retained:
        e640.guard(deadline)
        bank = banks[i//2]
        count = len(bank)-1
        delta = bank[1:]-bank[0]
        design[pointer:pointer+count] = np.einsum('i,jk->jik',qmap[i],delta).reshape(count,coefficients)
        pointer += count
    need(pointer == equations and np.isfinite(design).all(), 'complete-e640-retained-constraint-proposal')
    basis = e640.complete_orthogonal(design.T)
    e640.guard(deadline)
    right = e640.canonical_columns(basis[:,-width:]).reshape(rank,d,width)
    need(np.isfinite(left).all() and np.isfinite(right).all(), 'complete-finite-stored-rank-chart')
    dims = {'rank_upper':rank,'chart_columns':width,'annihilator_endpoints':len(removed),
            'retained_endpoints':len(retained),'retained_scalar_rows':equations,
            'full_fixed_left_coefficients':coefficients,'ideal_null_dimension_lower':coefficients-equations}
    return Chart(left,right,dims)


def whole_bank_cycle(n):
    need(type(n) is int and n > 1, 'at-least-two-whole-banks')
    sorted_ids = sorted(range(n),key=lambda i:(sha256(f'{DOMAIN}|{i}'.encode('ascii')).digest(),i))
    output = np.empty(n,dtype=np.int64)
    for a,b in zip(sorted_ids,sorted_ids[1:]+sorted_ids[:1],strict=True):
        output[a] = b
    need(np.array_equal(np.sort(output),np.arange(n)) and np.all(output != np.arange(n)),
         'complete-whole-bank-derangement')
    return output


def complete_rows(offset, bank_assignment):
    total = 2*(int(offset[-1])-len(bank_assignment))
    endpoint,bank,anchor,slot = (np.empty(total,dtype=np.int64) for _ in range(4))
    at = 0
    for q in range(2*len(bank_assignment)):
        b = bank_assignment[q//2]
        lo,hi = offset[b:b+2]
        count = hi-lo-1
        line = slice(at,at+count)
        endpoint[line],bank[line],anchor[line],slot[line] = q,b,lo,np.arange(lo+1,hi,dtype=np.int64)
        at += count
    need(at == total, 'complete-canonical-j-minus-zero-row-order')
    return Rows(endpoint,bank,anchor,slot)


def channel_matrix(chart):
    r,d,s = chart.coefficients.shape
    return np.ascontiguousarray(chart.coefficients.transpose(1,0,2).reshape(d,r*s),dtype='<f8')


def nominal_rows(query, keys, chart, observations, deadline):
    r,_,s = chart.coefficients.shape
    q = query @ chart.left
    k = (keys @ channel_matrix(chart)).reshape(len(keys),r,s)
    output = np.empty((len(observations),s),dtype='<f8')
    for start in range(0,len(observations),BLOCK):
        e640.guard(deadline)
        lane = observations.select(slice(start,start+BLOCK))
        output[start:start+len(lane)] = np.einsum('br,brs->bs',q[lane.query],k[lane.slot]-k[lane.anchor])
    need(np.isfinite(output).all(), 'finite-complete-cross-proposal-rows')
    return output


class ExactChart:
    """Independent outward score map on raw FP32 inputs and stored binary64 factors."""
    def __init__(self, query, keys, chart, deadline):
        r,_,s = chart.coefficients.shape
        self.width, self.rank = s,r
        e640.guard(deadline)
        self.query = iv.matmul(iv.point(query),iv.point(chart.left))
        right = channel_matrix(chart)
        self.key = tuple(np.empty((len(keys),r,s),dtype='<f8') for _ in range(2))
        for start in range(0,len(keys),BLOCK):
            e640.guard(deadline)
            block = keys[start:start+BLOCK]
            projected = iv.matmul(iv.point(block),iv.point(right))
            for a,b in zip(self.key,projected,strict=True):
                a[start:start+len(block)] = b.reshape(len(block),r,s)

    def bounds(self, rows):
        q = iv.expand(iv.index(self.query,rows.query),2)
        k = out.minus(iv.index(self.key,rows.slot),iv.index(self.key,rows.anchor))
        return iv.finite(out.add_all(out.multiply(q,k),1))


def frobenius_upper(interval):
    return float(iv.sqrt_limit(float(iv.reduce_all(out.square(interval))[1]), True))


def own_bank_upper(projected, rows, deadline):
    peak = squares = 0.0
    for start in range(0,len(rows),BLOCK):
        e640.guard(deadline)
        block = projected.bounds(rows.select(slice(start,start+BLOCK)))
        peak = max(peak,float(np.max(out.abs_upper(block))))
        squares = float(out.upper(squares+float(iv.reduce_all(out.square(block))[1])))
    need(isfinite(squares) and isfinite(peak), 'finite-old-own-bank-upper-bound')
    return {'original_j_minus_zero_rows':len(rows),'maximum_absolute_entry_upper':peak,
            'original_operator_frobenius_upper':float(iv.sqrt_limit(squares,True))}


def inverse_certificate(nominal, exact, *, proposed=None):
    n = nominal.shape[0]
    need(nominal.shape == (n,n) and exact[0].shape == (n,n) and exact[1].shape == (n,n)
         and np.isfinite(nominal).all() and n > 0, 'complete-square-interval-inverse-contract')
    iv.finite(exact)
    result = {'certificate_pass':False,'status':'inverse-proposal-singular-or-failed',
              'inverse_residual_frobenius_upper':None,'inverse_frobenius_upper':None,'frame_gain_lower':None}
    try:
        inverse = np.linalg.solve(nominal,np.eye(n,dtype='<f8')) if proposed is None else proposed
    except np.linalg.LinAlgError:
        return result
    if inverse.shape != (n,n) or not np.isfinite(inverse).all() or np.max(np.abs(inverse)) > 2.**60:
        return result | {'status':'inverse-outside-frozen-numeric-range'}
    try:
        B = iv.point(np.ascontiguousarray(inverse,dtype='<f8'))
        residual = iv.finite(out.minus(iv.point(np.eye(n,dtype='<f8')),iv.matmul(B,exact,tight=True)))
        ebar,bbar = frobenius_upper(residual),frobenius_upper(B)
    except (ArithmeticError, ValueError):
        return result | {'status':'outward-inverse-certificate-unavailable'}
    result |= {'inverse_residual_frobenius_upper':ebar,'inverse_frobenius_upper':bbar}
    if not (isfinite(ebar) and isfinite(bbar) and 0 < bbar and ebar < 1):
        return result | {'status':'outward-inverse-residual-not-below-one'}
    gap = float(out.lower(float(out.lower(1.0-ebar))/bbar))
    if not (isfinite(gap) and gap > 0):
        return result | {'status':'no-positive-directed-frame-lower'}
    return result | {'certificate_pass':True,'status':'finite-positive-frame-certificate','frame_gain_lower':gap}


def relative_rank(singular, cutoff):
    return int((singular > cutoff).sum())


def subset_census(nominal, rows, cutoff):
    landmarks = tuple(x for x in (1,2,4,8,16,32,60) if x < len(rows)) + (len(rows),)
    ranks = {str(k):relative_rank(np.linalg.svd(nominal[:k],compute_uv=False),cutoff) for k in landmarks}
    return {'scalar_rows':len(rows),'contributing_query_sides':int(np.unique(rows.query).size),
            'contributing_query_components':int(np.unique(rows.query//2).size),
            'contributing_assigned_banks':int(np.unique(rows.bank).size),
            'nominal_prefix_relative_ranks':ranks}


def whole_frame_census(banks, cross, nominal, singular, cutoff):
    # A key identical to ordinal zero gives an exact zero row independent of QR.
    duplicate_keys = 2*sum(int(np.count_nonzero(np.all(bank[1:] == bank[0],axis=1))) for bank in banks)
    width = nominal.shape[1]
    return {'source_fit_components':len(banks),'original_query_endpoints':2*len(banks),
            'total_source_bank_slots':sum(map(len,banks)),'deranged_whole_banks':len(banks),
            'self_assigned_banks':0,'cross_j_minus_zero_rows':len(cross),'cross_response_columns':width,
            'cross_identical_anchor_key_zero_rows':duplicate_keys,
            'cross_nominal_all_zero_rows':int(np.count_nonzero(np.all(nominal == 0,axis=1))),
            'cross_full_nominal_relative_rank':relative_rank(singular,cutoff),
            'relative_rank_cutoff_hex':REL_TOL.hex(),'relative_rank_reference':'complete-cross-frame-largest-nominal-singular-value',
            'absolute_nominal_rank_cutoff':float(cutoff),'whole_bank_and_endpoint_marginals_preserved':True}


def _scan(query,banks,deadline,rank,width,*,native):
    e640.verify_geometry(query,banks)
    e640.guard(deadline)
    if native:
        need(query.shape == (470,384) and len(banks) == 235 and sum(map(len,banks)) == 11794,
             'exact-e640-original-fit-shape')
    chart = proposal_chart(query,banks,rank,width,deadline)
    if native:
        need(chart.dimensions == {'rank_upper':6,'chart_columns':60,'annihilator_endpoints':378,
                                  'retained_endpoints':92,'retained_scalar_rows':2244,
                                  'full_fixed_left_coefficients':2304,'ideal_null_dimension_lower':60},
             'exact-e640-original-fit-constraint-census')
    offsets = np.concatenate(([0],np.cumsum([len(b) for b in banks],dtype=np.int64)))
    keys = np.ascontiguousarray(np.concatenate(banks,axis=0),dtype='<f8')
    cross = complete_rows(offsets,whole_bank_cycle(len(banks)))
    own = complete_rows(offsets,np.arange(len(banks),dtype=np.int64))
    if native:
        need(len(cross) == len(own) == 23118, 'exact-authorized-complete-original-and-cross-row-counts')
    need(len(cross) >= width, 'enough-observation-rows-for-fixed-width')
    nominal = nominal_rows(query,keys,chart,cross,deadline)
    e640.guard(deadline)
    _,_,pivots = linalg.qr(nominal.T,mode='economic',pivoting=True,check_finite=False)
    e640.guard(deadline)
    chosen = np.asarray(pivots[:width],dtype=np.int64)
    canon = np.arange(width,dtype=np.int64)*len(cross)//width
    need(np.unique(chosen).size == np.unique(canon).size == width, 'fixed-two-same-size-distinct-row-subsets')
    singular = np.linalg.svd(nominal,compute_uv=False)
    cutoff = REL_TOL*singular[0]
    frame = whole_frame_census(banks,cross,nominal,singular,cutoff)
    projected = ExactChart(query,keys,chart,deadline)
    selection = {}
    for label,subset in (('pivoted_qr',chosen),('canonical_spread',canon)):
        e640.guard(deadline)
        rows = cross.select(subset)
        point = nominal[subset]
        selection[label] = subset_census(point,rows,cutoff) | inverse_certificate(point,projected.bounds(rows))
    old = own_bank_upper(projected,own,deadline)
    best = selection['pivoted_qr']
    stronger = best['certificate_pass'] and best['frame_gain_lower'] > old['original_operator_frobenius_upper']
    result = {'dimension_certificate':chart.dimensions,'complete_cross_census':frame,
              'fixed_same_size_observation_subsets':selection,'stored_chart_old_observation_bound':old,
              'selected_cross_chart_injective':best['certificate_pass'],
              'minimum_new_scalars_for_selected_gain_certified':width if stronger else None,
              'ideal_exact_null_chart_dimension':width,
              'only_geometry_and_numerical_certificates':True,
              'source_rows_factors_selected_ids_or_score_rows_emitted':False}
    e640.guard(deadline)
    return result


def investigate(query,banks,deadline):
    """Consume only the admitted old-fit numeric loader output. Return aggregates."""
    return _scan(query,banks,deadline,RANK,WIDTH,native=True)

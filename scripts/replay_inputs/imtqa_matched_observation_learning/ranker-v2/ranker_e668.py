"""Fit-only convex diagonal readout with independent outward certification."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from math import fsum
import numpy as np

import interval_e668 as iv

ARMS=('row-rival-only','column-rival-only','mixed')
SCORE_ARMS=('base','row','column','mixed')
TEMPERATURE=10.
CHART_CAP=64
EIGEN_REL=1e-8
ITERATIONS=8192
BOUNDARY_REL=1e-6
GAP=1e-7
PAD=1.-2.**-40
STEP_SAFETY=.95
UNIT_TOL=2.**-19
need=iv.require


@dataclass(frozen=True)
class Carrier:
    base:np.ndarray
    features:np.ndarray
    indptr:np.ndarray
    atoms:np.ndarray
    request_bank:np.ndarray


@dataclass(frozen=True)
class Chart:
    basis:np.ndarray
    r:tuple
    diagnostics:dict


@dataclass(frozen=True)
class Solution:
    chart:Chart
    u:np.ndarray
    w:np.ndarray
    report:dict


def _check_exact_embeddings(a):
    need(type(a) is np.ndarray and a.dtype==np.float32 and a.ndim==2 and
         all(x>0 for x in a.shape) and a.shape[1]<=512 and np.isfinite(a).all(),
         'finite-frozen-fp32-feature-table')
    norm=np.sum(np.square(a,dtype=np.float64),axis=1)
    need(np.max(np.abs(norm-1.0))<=UNIT_TOL,'same-unit-encoder-features')


def carrier(q,k,bank_ptr,requests,token_atom):
    """Frozen FP32 queries and bank atoms, retaining complete original occurrence banks."""
    _check_exact_embeddings(q)
    _check_exact_embeddings(k)
    need(q.shape[1]==k.shape[1] and type(bank_ptr) is type(requests) is type(token_atom) is np.ndarray
         and bank_ptr.dtype==requests.dtype==np.dtype('<i8') and token_atom.dtype==np.dtype('<i4')
         and bank_ptr.ndim==requests.ndim==token_atom.ndim==1 and requests.shape==(len(q),)
         and token_atom.shape==(len(k),) and len(bank_ptr)>=2 and bank_ptr[0]==0 and bank_ptr[-1]==len(k)
         and np.all(np.diff(bank_ptr)>=2) and np.all((requests>=0)&(requests<len(bank_ptr)-1))
         and set(map(int,requests))==set(range(len(bank_ptr)-1)) and np.min(token_atom)>=0,
         'complete-indexed-all-original-candidates')
    counts=np.diff(bank_ptr)[requests]
    ptr=np.concatenate((np.zeros(1,dtype='<i8'),np.cumsum(counts,dtype='<i8')))
    n,width=int(ptr[-1]),q.shape[1]
    need(n<=30000 and len(q)<=1024,'bounded-complete-numerical-carrier')
    products=np.empty((n,width),dtype='<f8')
    reference=np.empty(n,dtype='<f8')
    atoms=np.empty(n,dtype='<i4')
    for i,bank in enumerate(requests):
        a,b=ptr[i:i+2]
        l,r=bank_ptr[bank:bank+2]
        # Binary32 x binary32 is exact as binary64, including finite subnormals.
        values=np.multiply(k[l:r],q[i],dtype=np.float64)
        products[a:b]=values
        reference[a:b]=[fsum(row) for row in values]
        atoms[a:b]=token_atom[l:r]
        for alias in np.unique(atoms[a:b]):
            found=np.flatnonzero(atoms[a:b]==alias)+a
            need(np.array_equal(products[found],np.broadcast_to(products[found[0]],(len(found),width))),
                 'repeated-token-alias-has-identical-feature')
    for v in (reference,products,ptr,atoms):
        v.flags.writeable=False
    req=np.array(requests,dtype='<i8',copy=True)
    req.flags.writeable=False
    return Carrier(reference,products,ptr,atoms,req)


def embeddings_from_e665(payload,encoder):
    """Pure keyless use of the original E665 strict eager CPU token/batch methods."""
    need(type(payload) is dict and set(payload)=={'banks','requests'},'blind-candidate-payload-fields')
    banks,requests=payload['banks'],payload['requests']
    need(type(banks) is type(requests) is list and banks and requests and
         all(type(bank) is dict and set(bank)=={'bank','passages'} for bank in banks) and
         all(type(row) is dict and set(row)=={'request','bank','query'} for row in requests),
         'opaque-blind-bank-and-request-rows')
    bank_ids=[bank['bank'] for bank in banks]
    req_ids=[row['request'] for row in requests]
    need(len(set(bank_ids))==len(banks) and len(set(req_ids))==len(requests)
         and bank_ids==sorted(bank_ids) and req_ids==sorted(req_ids),'frozen-opaque-role-order')
    bank_num={bank:i for i,bank in enumerate(bank_ids)}
    queries=[row['query'] for row in requests]
    passages=[s for bank in banks for s in bank['passages']]
    need(all(type(s) is str and s.startswith('query: ') for s in queries)
         and all(type(s) is str and s.startswith('passage: ') for s in passages),
         'exact-e665-query-and-role-carrier-prefixes')
    received=encoder.tokens([*queries,*passages])
    tokens,lane=encoder.encode(received.values())
    lex={tok:i for i,tok in enumerate(sorted(set(received[s] for s in passages)))}
    q=np.array([tokens[received[s]] for s in queries],dtype='<f4')
    k=np.array([tokens[received[s]] for s in passages],dtype='<f4')
    refs=np.array([bank_num[row['bank']] for row in requests],dtype='<i8')
    widths=np.array([len(bank['passages']) for bank in banks],dtype='<i8')
    ptr=np.concatenate((np.zeros(1,dtype='<i8'),widths.cumsum(dtype='<i8')))
    input_features=carrier(q,k,ptr,refs,np.array([lex[received[s]] for s in passages],dtype='<i4'))
    counts={'queries':len(q),'banks':len(banks),'candidate_occurrences':len(input_features.base),
            'unique_token_rows':len(tokens),'maximum_tokens_without_truncation':max(map(len,tokens)),
            'unique_token_rows_by_padded_width':lane}
    return input_features,counts


def _bands(fin):
    f=fin.features
    length=np.diff(fin.indptr)
    weighted=np.empty_like(f)
    row_lo,row_hi=np.empty_like(f),np.empty_like(f)
    for i,n in enumerate(length):
        p,r=fin.indptr[i:i+2]
        scale=iv.sqrt_inverse_bounds(len(length)*int(n))
        local=f[p:r]
        row_lo[p:r],row_hi[p:r]=iv.mul(iv.center(iv.point(local)),scale)
        weighted[p:r]=(local-np.mean(local,axis=0))*(1.0/np.sqrt(len(length)*int(n)))
    return weighted,(row_lo,row_hi)



def select_spectrum(val,error):
    eigen_lo,eigen_hi=iv.lo(val-error),iv.hi(val+error)
    need(eigen_lo[0]>0,'strictly-supported-leading-fit-contrast')
    tau_lo,tau_hi=iv.mul((eigen_lo[0],eigen_hi[0]),iv.point(EIGEN_REL))
    strong=eigen_lo>=tau_hi
    weak=eigen_hi<tau_lo
    need(np.all(strong|weak),'certified-relative-eigen-support-floor')
    supported=int(np.count_nonzero(strong))
    need(supported>0 and np.all(strong[:supported]) and not np.any(strong[supported:]),'ordered-positive-fit-support')
    r=min(CHART_CAP,supported)
    initial=r
    if r<supported:
        # Work leftwards through an entire certified consecutive boundary block.
        while r:
            lower,upper=iv.sub((eigen_lo[r-1],eigen_hi[r-1]),(eigen_lo[r],eigen_hi[r]))
            if lower>tau_hi:
                break
            need(upper<=tau_lo,'certified-truncated-spectral-block-boundary')
            r-=1
    need(r>0,'nonempty-common-spectral-chart')
    return r,initial,supported,eigen_lo

def certified_chart(fin):
    x,w_bounds=_bands(fin)
    g=x.T@x
    h=iv.covariance(w_bounds)
    val,vec=np.linalg.eigh(g)
    val,vec=val[::-1].copy(),vec[:,::-1].copy()
    d=len(val)
    peak=np.argmax(np.abs(vec),axis=0)
    vec*=np.where(vec[peak,np.arange(d)]<0,-1.,1.)
    orth=iv.max_abs_rows(iv.combine_symmetric(iv.sub(iv.exact_dot(vec.T,vec),iv.point(np.eye(d)))))
    need(orth<.5,'positive-finite-numerical-eigenbasis')
    factor=iv.mul(iv.point(vec),iv.point(val[None,:]))
    recon=iv.combine_symmetric(iv.dot_bounds(factor,iv.point(vec.T.copy())))
    error=iv.max_abs_rows(iv.combine_symmetric(iv.sub(h,recon)))
    # Polar Q = O S. ||S-I|| ≤ ||Q^T Q-I||; ||Q||≤sqrt(1+eps)<2.
    error=float(iv.hi(error+iv.hi(iv.hi(3*orth)*np.max(np.abs(val)))))
    r,initial,supported,eigen_lo=select_spectrum(val,error)
    basis=np.ascontiguousarray(vec[:,:r]/np.sqrt(val[:r]),dtype='<f8')
    whiten=iv.combine_symmetric(iv.dot_bounds(iv.dot_bounds(iv.point(basis.T),h),iv.point(basis)))
    rms=iv.rmse_bounds(iv.point(fin.base),fin.indptr,True)
    radius=float(iv.lo(.25*rms[0])),float(iv.hi(.25*rms[1]))
    need(0<radius[0]<=radius[1],'positive-fit-centered-cosine-radius')
    basis.flags.writeable=False
    return Chart(basis,radius,{
        'source_feature_width':d,'supported_count':supported,'chart_width':r,
        'boundary_block_removed_retained_columns':initial-r,'eig_orthogonality_error_upper':orth,
        'independent_weyl_eigen_error_bound_upper':error,
        'retained_eigen_last_lower':float(eigen_lo[r-1]),
        'fit_centered_baseline_rms':list(rms),'fit_radius':list(radius),
        'centered_whitening_deviation_row_sum_upper':
            iv.max_abs_rows(iv.combine_symmetric(iv.sub(whiten,iv.point(np.eye(r))))),
    })


def expansion(payload,supervision):
    """Canonical row, column and mixed edge arrays and locked diagnostic lanes."""
    need(type(supervision) is dict and set(supervision)=={'gadgets','endpoints'},
         'learning-supervision-only-roster')
    endpoints,gadgets=supervision['endpoints'],supervision['gadgets']
    requests=payload['requests']
    need(type(endpoints) is type(gadgets) is list and len(endpoints)==len(requests)==2*len(gadgets)
         and len(gadgets)>0 and len(gadgets)%2==0,'complete-even-matched-gadgets')
    arms={a:[] for a in ARMS}
    selected=[]
    seen=set()
    bank_width={b['bank']:len(b['passages']) for b in payload['banks']}
    for qrow,e in zip(requests,endpoints,strict=True):
        need(type(e) is dict and set(e)=={'target','row_rivals','column_rivals'},'locked-evidence-lane-diagnostic-only')
        m=bank_width[qrow['bank']]
        a,b=e['row_rivals'],e['column_rivals']
        target=e['target']
        need(type(target) is int and 0<=target<m and type(a) is type(b) is list and a and b and
             all(type(t) is int and 0<=t<m and t!=target for t in (*a,*b))
             and len(set(a))==len(a) and len(set(b))==len(b) and not set(a)&set(b),
             'complete-distinct-eligible-native-ordinals')
    for gadget in gadgets:
        need(type(gadget) is dict and set(gadget)=={'requests','gold','row_rivals','column_rivals','mixed_lane'},
             'exact-supervision-gadget-fields')
        left,right=(gadget['row_rivals'],gadget['column_rivals'])
        ids,gt=gadget['requests'],gadget['gold']
        need(all(type(x) is list and len(x)==2 and all(type(j) is int for j in x) for x in (left,right,ids,gt))
             and right==left[::-1] and len(set(gt+left))==4 and len(set(ids))==2
             and all(0<=i<len(requests) and i not in seen for i in ids)
             and requests[ids[0]]['bank']==requests[ids[1]]['bank']
             and gadget['mixed_lane'] in ('row','column'),'exact-two-query-four-ordinal-matched-gadget')
        seen.update(ids)
        selected.append(gadget['mixed_lane'])
        for i,g,a,b in zip(ids,gt,left,right,strict=True):
            e=endpoints[i]
            need(e['target']==g and a in e['row_rivals'] and b in e['column_rivals'],
                 'true-lane-membership-before-fit')
            arms[ARMS[0]].append((i,g,a))
            arms[ARMS[1]].append((i,g,b))
            arms[ARMS[2]].append((i,g,a if gadget['mixed_lane']=='row' else b))
    need(seen==set(range(len(requests))) and Counter(selected)=={'row':len(gadgets)//2,'column':len(gadgets)//2},
         'equal-sized-locked-mixed-gadgets')
    return {k:np.array(v,dtype='<i8') for k,v in arms.items()},endpoints


def _arms(fin,edges):
    need(type(edges) is dict and tuple(edges)==ARMS,'exact-listed-fit-arm-roster')
    reference=None
    prepared={}
    for name in ARMS:
        rows=edges[name]
        need(type(rows) is np.ndarray and rows.dtype==np.dtype('<i8') and rows.shape==(len(fin.indptr)-1,3),
             'complete-edge-exposure-shape')
        q,g,k=rows.T
        need(np.array_equal(np.sort(q),np.arange(len(q))) and np.all(g>=0) and np.all(k>=0)
             and np.all(g!=k) and np.all(np.maximum(g,k)<np.diff(fin.indptr)[q]),
             'one-valid-complete-edge-per-fixed-query')
        keys=tuple(sorted(zip(map(int,fin.request_bank[q]),map(int,k),strict=True)))
        if reference is None:
            reference=(q.copy(),g.copy(),keys)
        need(np.array_equal(q,reference[0]) and np.array_equal(g,reference[1]) and keys==reference[2],
             'matched-query-positive-negative-multisets-and-order')
        offset=fin.indptr[q]
        prepared[name]=(offset+g,offset+k)
    return prepared


def lifted_edges(fin,basis,g,k):
    feat=iv.sub(iv.point(fin.features[g]),iv.point(fin.features[k]))
    lifted=iv.dot_bounds(feat,iv.point(basis))
    b=iv.sub(iv.point(fin.base[g]),iv.point(fin.base[k]))
    x=(fin.features[g]-fin.features[k])@basis
    offset=fin.base[g]-fin.base[k]
    return x,offset,lifted,b


def _proposal(x,b,radius,step):
    u=np.zeros(x.shape[1],dtype=np.float64)
    for _ in range(ITERATIONS):
        margins=TEMPERATURE*(x@u+b)
        # Stable sigmoid on negative margins without clipping any finite margin.
        exp=np.exp(-np.abs(margins))
        p=np.where(margins>=0,exp/(1+exp),1/(1+exp))
        grad=-(TEMPERATURE/len(x))*(x.T@p)
        u-=step*grad
        norm=np.linalg.norm(u)
        if norm>radius:
            u*=radius/norm
    return np.ascontiguousarray(u)


def base_plus_residual(fin,w):
    need(type(w) is np.ndarray and w.dtype==np.dtype('<f8') and w.shape==(fin.features.shape[1],)
         and np.isfinite(w).all(),'sealed-affine-diagonal-coefficient-state')
    residual=np.array([fsum(row*w) for row in fin.features],dtype='<f8')
    result=fin.base+residual
    need(np.isfinite(result).all(),'finite-all-original-candidate-scores')
    return result


def _arm_certificate(fin,chart,u,served,lifted,b,g,k):
    chart_feasible=sum((Fraction(float(v))**2 for v in u),Fraction())<=Fraction(chart.r[0])**2
    n=len(g)
    u_norm=iv.norm2_interval(iv.point(u),0)
    reaches=chart_feasible and float(u_norm[0])>=float(iv.hi(chart.r[1]*(1-BOUNDARY_REL)))
    z=iv.add(iv.squeeze(iv.dot_bounds(lifted,iv.point(u[:,None])),1),b)
    exact_model_margins=iv.mul(z,iv.point(TEMPERATURE))
    p=iv.probability(exact_model_margins)
    gradient=iv.divide(iv.sum_bounds(iv.mul(lifted,iv.mul(tuple(x[:,None] for x in p),
                                                        iv.point(-TEMPERATURE))),0),n)
    gnorm=iv.norm2_interval(gradient,0)
    inner=iv.sum_bounds(iv.mul(gradient,iv.point(u)),0)
    gap=max(0.,float(iv.hi(iv.hi(chart.r[1]*gnorm[1])+inner[1])))
    returned=iv.mul(iv.sub(iv.point(served[g]),iv.point(served[k])),iv.point(TEMPERATURE))
    transport=float(iv.divide(iv.sum_bounds(iv.point(iv.magnitude(iv.sub(returned,exact_model_margins))),0),n)[1])
    outward_gap=float(iv.hi(gap+transport))
    realized=iv.sub(iv.point(served),iv.point(fin.base))
    centered=iv.rmse_bounds(realized,fin.indptr,True)
    raw=iv.rmse_bounds(realized,fin.indptr,False)
    served_rms_matches_radius=(centered[0]>=float(iv.hi(chart.r[1]*(1-BOUNDARY_REL))) and
                               centered[1]<=float(iv.lo(chart.r[0]*(1+BOUNDARY_REL))))
    exact_fit_loss=iv.loss_bounds(returned)
    zero_gradient=iv.divide(iv.sum_bounds(iv.mul(lifted,iv.mul(
        tuple(x[:,None] for x in iv.probability(iv.mul(b,iv.point(TEMPERATURE)))),
        iv.point(-TEMPERATURE))),0),n)
    return {
        'charted_norm':list(map(float,u_norm)),'feasible_exact_against_radius_lower':bool(chart_feasible),
        'boundary_qualified':bool(reaches),'realized_centered_fit_rms_matches_radius':bool(served_rms_matches_radius),
        'realized_fit_centered_rms':list(centered),'realized_fit_raw_rms':list(raw),
        'certified_loss_gap_upper':outward_gap,'charted_linearization_gap_upper':gap,
        'served_loss_transport_bound_upper':transport,'gap_qualified':bool(outward_gap<=GAP),
        'returned_supervised_pair_loss':list(exact_fit_loss),
        'actual_weighted_zero_gradient_norm':list(map(float,iv.norm2_interval(zero_gradient,0))),
    }, zero_gradient


def fit(fin,edges):
    fitted=_arms(fin,edges)
    chart=certified_chart(fin)
    # All three receive the exact same step; each upper uses its true enclosed rows.
    design={arm:lifted_edges(fin,chart.basis,*fitted[arm]) for arm in ARMS}
    curvature=[]
    for arm in ARMS:
        wrapped=design[arm][2]
        gram=iv.combine_symmetric(iv.dot_bounds(tuple(z.T for z in wrapped),wrapped))
        curvature.append(float(iv.hi(iv.hi(25.*iv.max_abs_rows(gram))/len(wrapped[0]))))
    limit=max(curvature)
    need(0<limit<np.inf,'positive-shared-logistic-smoothness-upper')
    step=float(iv.lo(STEP_SAFETY/limit))
    project_radius=float(iv.lo(PAD*chart.r[0]))
    coefficients=[]; served_weights=[]; reports={}; init={}
    for arm in ARMS:
        x,b,wrapped,offset=design[arm]
        u=_proposal(x,b,project_radius,step)
        w=np.array(chart.basis@u,dtype='<f8')
        served=base_plus_residual(fin,w)
        report,init[arm]=_arm_certificate(fin,chart,u,served,wrapped,offset,*fitted[arm])
        coefficients.append(u)
        served_weights.append(w)
        reports[arm]=report
    lower=min(r['realized_fit_centered_rms'][0] for r in reports.values())
    upper=max(r['realized_fit_centered_rms'][1] for r in reports.values())
    realized_relative=float(iv.hi(float(iv.hi(upper/lower))-1.)) if lower>0 else None
    agrees=realized_relative is not None and realized_relative<=BOUNDARY_REL
    admitted=agrees and all(r['boundary_qualified'] and r['gap_qualified'] and
                           r['realized_centered_fit_rms_matches_radius'] for r in reports.values())
    initial_delta=iv.sub(init[ARMS[0]],init[ARMS[1]])
    ga,ka=fitted[ARMS[0]]
    gb,kb=fitted[ARMS[1]]
    need(np.array_equal(ga,gb),'identical-gold-occurrences-before-dyad-diagnostic')
    needed=iv.sub(iv.point(fin.features[kb]),iv.point(fin.features[ka]))
    exact_dyad_delta=iv.divide(iv.sum_bounds(needed,0),len(ka))
    chart_dyad_delta=iv.squeeze(iv.dot_bounds(iv.point(chart.basis.T),
        tuple(z[:,None] for z in exact_dyad_delta)),1)
    return Solution(chart,np.stack(coefficients),np.stack(served_weights),{
        'status':'admitted-fit' if admitted else 'closed-fit-admission', 'admitted':admitted,
        'iterations_each':ITERATIONS,'step':step,'shared_loss_smoothness_upper':limit,
        'projection_radius_inner':project_radius,'chart':chart.diagnostics,'pairwise_realized_fit_rms_qualified':agrees,
        'pairwise_realized_fit_rms_relative_spread_upper':realized_relative,
        'matched_supervised_edges_per_arm':len(fin.indptr)-1,
        'complete_fit_candidate_occurrences':len(fin.base),
        'arms':reports,
        'unweighted_row_minus_column_meandiag_dyad_norm':list(map(float,iv.norm2_interval(exact_dyad_delta,0))),
        'unweighted_row_minus_column_mean_chart_dyad_norm':list(map(float,iv.norm2_interval(chart_dyad_delta,0))),
        'weighted_zero_gradient_row_minus_column_norm':
            list(map(float,iv.norm2_interval(initial_delta,0))),
    })


def blind_rank(fin,selected):
    """Call after an externally authenticated fit seal. It consumes no targets."""
    need(type(selected) is Solution and selected.report['admitted'] is True,
         'prior-qualified-fit-required-for-blind-rank')
    values=np.stack([fin.base,*(base_plus_residual(fin,w) for w in selected.w)])
    ranking=np.empty(values.shape,dtype='<i4')
    for i,j in zip(fin.indptr[:-1],fin.indptr[1:],strict=True):
        order=np.arange(j-i,dtype='<i4')
        for arm in range(4):
            ranking[arm,i:j]=np.lexsort((order,-values[arm,i:j]))
    return {'scores':values,'ranked_ordinals':ranking,'candidate_indptr':fin.indptr,'atom_ref':fin.atoms}


def numeric_pin(array):
    a=np.ascontiguousarray(array)
    prefix=f'{a.dtype.str}|{a.shape}\n'.encode('ascii')
    return sha256(prefix+a.tobytes()).hexdigest()


def tune_diagnostics(fin, selected, edges, endpoints):
    prepared=_arms(fin,edges)
    packet=blind_rank(fin,selected)
    values,ordered=packet['scores'],packet['ranked_ordinals']
    need(type(endpoints) is list and len(endpoints)==len(fin.indptr)-1,'complete-locked-tune-lane')
    counts={arm:Counter() for arm in SCORE_ARMS}
    margins={arm:{'row':[],'column':[]} for arm in SCORE_ARMS}
    for q,item in enumerate(endpoints):
        i,j=fin.indptr[q:q+2]
        target=item['target']
        need(type(target) is int and 0<=target<j-i,'locked-tune-target-index')
        lanes={name:tuple(item[name+'_rivals']) for name in ('row','column')}
        for arm,key in enumerate(SCORE_ARMS):
            scores=values[arm,i:j]
            both=True
            for name,rivals in lanes.items():
                need(rivals and all(type(x) is int and 0<=x<j-i and x!=target for x in rivals),
                     'locked-tune-rival-ordinals')
                worst=min(float(scores[target])-float(scores[x]) for x in rivals)
                margins[key][name].append(worst)
                counts[key]['strict_'+name]+=int(worst>0)
                both=both and worst>0
            counts[key]['joint_strict']+=int(both)
            counts[key]['top_one']+=int(ordered[arm,i]==target)
            counts[key]['complete_at_five']+=int(target in ordered[arm,i:min(j,i+5)])
    losses={}
    realized={}
    for arm,key in enumerate(SCORE_ARMS):
        scores=values[arm]
        realized[key]=list(iv.rmse_bounds(iv.sub(iv.point(scores),iv.point(fin.base)),fin.indptr,True))
        losses[key]={}
        for schedule,(p,n) in prepared.items():
            margin=iv.mul(iv.sub(iv.point(scores[p]),iv.point(scores[n])),iv.point(TEMPERATURE))
            losses[key][schedule]=list(iv.loss_bounds(margin))
    return {'technical_pass':True,'selection_performed':False,'rows':len(endpoints),
            'candidate_occurrences':len(fin.base),'counts':{k:dict(c) for k,c in counts.items()},
            'mean_worst_lane_margin':{k:{s:fsum(a)/len(a) for s,a in v.items()} for k,v in margins.items()},
            'scheduled_pair_losses':losses,'centered_score_change_rms':realized}

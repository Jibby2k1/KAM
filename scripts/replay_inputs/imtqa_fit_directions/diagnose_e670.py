"""Fit-only exact observation geometry and outward descent/endpoint diagnostics."""

from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np
import interval_e668 as iv
import ranker_e668 as rank

ROW,COLUMN,MIXED=rank.ARMS
ARMS=rank.ARMS
TEMPERATURE=rank.TEMPERATURE
need=rank.need


@dataclass(frozen=True)
class EmbeddingReplay:
    queries:np.ndarray
    banks:tuple[np.ndarray,...]


class PreserveNumericalWitness:
    """Reuse actual E668 feature extraction once, preserving typed q/k for E667 checks."""
    def __init__(self,encoder):
        self.assets,self.versions=encoder.assets,encoder.versions
        self.encoder=encoder
        self.token_rows=None
        self.encoded=None

    def tokens(self,texts):
        need(self.token_rows is None,'fit-tokenization-once')
        self.token_rows=self.encoder.tokens(texts)
        return self.token_rows

    def encode(self,rows):
        need(self.token_rows is not None and self.encoded is None,'fit-encoding-once')
        self.encoded,buckets=self.encoder.encode(rows)
        return self.encoded,buckets

    def witnesses(self,payload):
        pick=lambda s:self.encoded[self.token_rows[s]]
        qs=np.array([pick(row['query']) for row in payload['requests']],dtype='<f4')
        ks=tuple(np.array([pick(text) for text in bank['passages']],dtype='<f4') for bank in payload['banks'])
        for item in (qs,*ks):
            item.flags.writeable=False
        return EmbeddingReplay(qs,ks)


def qvec(v):
    return [Q(float(x)) for x in v]


def enclosed_fraction(z):
    proposal=float(z)
    if Q(proposal)==z:
        return proposal,proposal
    return (proposal,float(iv.hi(proposal))) if Q(proposal)<z else (float(iv.lo(proposal)),proposal)


def exact_array(a):
    return tuple(np.array(part,dtype='<f8') for part in zip(*(enclosed_fraction(x) for x in a),strict=True))


def scale(v,s):
    return iv.mul(v,iv.point(s))


def dot(u,v):
    return iv.sum_bounds(iv.mul(u,v),0)


def norm(v):
    return iv.norm2_interval(v,0)


def interval(v):
    return [float(v[0]),float(v[1])]


def positive_ratio(a,b):
    if float(b[0])<=0:
        return None
    reciprocal=float(iv.lo(1/float(b[1]))),float(iv.hi(1/float(b[0])))
    return iv.mul(a,reciprocal)


def cosine(a,b):
    normalized=positive_ratio(dot(a,b),iv.mul(norm(a),norm(b)))
    if normalized is None:
        return None
    low,high=interval(normalized)
    need(low<=1 and high>=-1,'geometric-cosine-bound-consistency')
    return [max(-1.,low),min(1.,high)]


def overlaps(a,b):
    return bool(np.all(np.maximum(a[0],b[0])<=np.minimum(a[1],b[1])))


def unit(v):
    return positive_ratio(v,norm(v))


def relative_interval(x, scale):
    cut=positive_ratio(x,scale)
    return None if cut is None else interval(cut)


def decompose(v, common_unit, special_unit, normalizer):
    if common_unit is None:
        return {'signed_common_projection':None,'orthogonal_norm':None,'signed_specialist_projection':None,
                'signed_common_fraction':None,'orthogonal_fraction':None,'signed_specialist_fraction':None}
    t=dot(v,common_unit)
    perp=iv.sub(v,iv.mul(common_unit,t))
    perp_norm=norm(perp)
    projection=dot(v,special_unit) if special_unit is not None else None
    return {'signed_common_projection':interval(t),'orthogonal_norm':interval(perp_norm),
            'signed_specialist_projection':None if projection is None else interval(projection),
            'signed_common_fraction':relative_interval(t,normalizer),
            'orthogonal_fraction':relative_interval(perp_norm,normalizer),
            'signed_specialist_fraction':None if projection is None else relative_interval(projection,normalizer)}

def exact_switches(fin,embedding,edges):
    """Each actual gadget: feature(R)-feature(C) equals (q1-q2) times (s-r), coordinate by coordinate."""
    _,width=fin.features.shape
    groups=len(edges[ROW])//2
    rows_a,rows_b=edges[ROW],edges[COLUMN]
    need(rows_a.shape==rows_b.shape==(2*groups,3) and len(embedding.queries)==len(fin.indptr)-1
         and len(embedding.banks)==max(fin.request_bank)+1,'complete-paired-fit-witness-geometry')
    total=[Q() for _ in range(width)]
    magnitude=[]
    for i in range(0,2*groups,2):
        (q1,g1,r),(q2,g2,s)=rows_a[i:i+2]
        (p1,h1,s2),(p2,h2,r2)=rows_b[i:i+2]
        need(q1==p1 and q2==p2 and q1!=q2 and g1==h1 and g2==h2 and r==r2 and s==s2
             and len({int(g1),int(g2),int(r),int(s)})==4
             and fin.request_bank[q1]==fin.request_bank[q2],'exact-same-bank-two-question-gadget')
        q0,qv=(qvec(embedding.queries[j]) for j in (q1,q2))
        bank=embedding.banks[fin.request_bank[q1]]
        kr,ks=qvec(bank[r]),qvec(bank[s])
        rows=[qvec(fin.features[fin.indptr[q]+k]) for q,k in ((q1,s),(q1,r),(q2,r),(q2,s))]
        need(len(q0)==len(qv)==len(kr)==len(ks)==width,'complete-exact-diagonal-feature-width')
        rhs=[]
        for a in range(width):
            exact=(q0[a]-qv[a])*(ks[a]-kr[a])
            lhs=rows[0][a]-rows[1][a]+rows[2][a]-rows[3][a]
            need(exact==lhs,'exact-e667-unweighted-two-switch-identity')
            total[a]+=exact
            rhs.append(exact)
        magnitude.append(sum(x*x for x in rhs))
    return tuple(total),groups,sum(x!=0 for x in magnitude)


def lift(chart,v):
    return iv.squeeze(iv.dot_bounds(iv.point(chart.basis.T),tuple(k[:,None] for k in v)),1)


def _weighted(p,x):
    return iv.mul(tuple(a[:,None] for a in p),x)


def _descent(x,p):
    return iv.divide(iv.sum_bounds(scale(_weighted(p,x),TEMPERATURE),0),len(x[0]))


def _abs_interval(x):
    h=iv.magnitude(x)
    lo,up=x
    finite=np.where((lo<=0)&(up>=0),0.,np.minimum(abs(lo),abs(up)))
    return finite,h


def descent_geometry(fin,chart,prepared):
    actual={}; zero={}; weights={}; xs={}
    for arm in ARMS:
        g,n=prepared[arm]
        _,_,lifted,b=rank.lifted_edges(fin,chart.basis,g,n)
        xs[arm]=lifted
        weights[arm]=iv.probability(scale(b,TEMPERATURE))
        actual[arm]=_descent(lifted,weights[arm])
        zero[arm]=_descent(lifted,iv.point(np.full(len(g),.5)))
    a,b=weights[ROW],weights[COLUMN]
    x,y=xs[ROW],xs[COLUMN]
    drift=iv.sub(a,b)
    average=scale(iv.add(a,b),.5)
    switched=_descent(iv.sub(x,y),average)
    unequal=_descent(iv.add(x,y),scale(drift,.5))
    measured=iv.sub(actual[ROW],actual[COLUMN])
    need(overlaps(iv.add(switched,unequal),measured),'symmetric-responsibility-decomposition-enclosure')
    gap=_abs_interval(drift)
    exact_neg_equal=fin.base[prepared[ROW][1]]==fin.base[prepared[COLUMN][1]]
    weighted={'unequal_base_negative_scores_and_responsibilities':int(np.count_nonzero(~exact_neg_equal)),
              'equal_base_negative_scores_and_responsibilities':int(np.count_nonzero(exact_neg_equal)),
              'mean_absolute_responsibility_difference':
                  interval(iv.divide(iv.sum_bounds(gap,0),len(exact_neg_equal))),
              'max_absolute_responsibility_difference':interval(tuple(np.max(v) for v in gap)),
              'equalized_within_query_responsibility_switch_norm':interval(norm(switched)),
              'unequal_responsibility_remainder_norm':interval(norm(unequal)),
              'cosine_switch_with_remainder':cosine(switched,unequal),
              'exact_algebraic_sum_independent_enclosures_overlap':True}
    return actual,zero,weighted


def scheme(desc,saved,radius):
    common=scale(iv.add(desc[ROW],desc[COLUMN]),.5)
    contrast=scale(iv.sub(desc[ROW],desc[COLUMN]),.5)
    common_unit=unit(common)
    h_perp=None if common_unit is None else iv.sub(contrast,iv.mul(common_unit,dot(contrast,common_unit)))
    axis=None if h_perp is None else unit(h_perp)
    relation=positive_ratio(norm(contrast),norm(common))
    result={}
    for arm,u in zip(ARMS,saved,strict=True):
        init=desc[arm]
        init_unit=unit(init)
        exact_saved=iv.point(u)
        proposed=None if init_unit is None else iv.mul(init_unit,radius)
        chord=None if proposed is None else interval(positive_ratio(norm(iv.sub(exact_saved,proposed)),radius))
        result[arm]={
            'initial_descent_norm':interval(norm(init)),
            'initial_descent_components':decompose(init,common_unit,axis,norm(init)),
            'saved_fit_components':decompose(exact_saved,common_unit,axis,radius),
            'initial_descent_cosine_to_saved_fit':cosine(init,exact_saved),
            'first_order_proxy_distance_over_fit_radius':chord,
            'first_order_linear_gain_fraction':(
                None if init_unit is None else interval(positive_ratio(dot(exact_saved,init_unit),radius))),
        }
    return {'common_norm':interval(norm(common)),'half_contrast_norm':interval(norm(contrast)),
            'contrast_over_common_norm':None if relation is None else interval(relation),
            'orthogonal_half_contrast_norm':None if h_perp is None else interval(norm(h_perp)),
            'orthogonal_share_of_half_contrast_norm':
                None if h_perp is None else relative_interval(norm(h_perp),norm(contrast)),
            'half_contrast_signed_projection_on_common':
                None if common_unit is None else interval(dot(contrast,common_unit)),
            'common_half_contrast_cosine':cosine(common,contrast),
            'common_axis_defined':common_unit is not None,'orthogonal_specialist_axis_defined':axis is not None,
            'initial_row_column_cosine':cosine(desc[ROW],desc[COLUMN]),'arms':result}


def diagnose(fin,selected,embedding,edges):
    need(type(selected) is rank.Solution and selected.report['admitted'] is True,
         'authorized-unchanged-admitted-fit-state')
    prepared=rank._arms(fin,edges)
    exact,gadgets,nonzero=exact_switches(fin,embedding,edges)
    mean=tuple(x/(2*gadgets) for x in exact)
    diagonal=exact_array(mean)
    charted=lift(selected.chart,diagonal)
    actual,zero,weight=descent_geometry(fin,selected.chart,prepared)
    # The pair gradient is the negative of descent. Temperature already multiplies both arms.
    expected_zero=scale(charted,TEMPERATURE/2)
    need(overlaps(expected_zero,iv.sub(zero[ROW],zero[COLUMN])),
         'exact-e667-zero-baseline-contrast-enclosure')
    diagnostics=selected.report
    for arm in ARMS:
        need(overlaps(norm(actual[arm]),diagnostics['arms'][arm]['actual_weighted_zero_gradient_norm']),
             'anchored-gradient-not-matching-archived-fit-certificate')
    need(overlaps(norm(diagonal),diagnostics['unweighted_row_minus_column_meandiag_dyad_norm'])
         and overlaps(norm(charted),diagnostics['unweighted_row_minus_column_mean_chart_dyad_norm'])
         and overlaps(norm(iv.sub(actual[ROW],actual[COLUMN])),
                      diagnostics['weighted_zero_gradient_row_minus_column_norm']),
         'original-fit-reference-geometry-does-not-match')
    final_row,final_column=(iv.point(v) for v in selected.u[:2])
    cross={a:{'anchored_vs_zero_descent_cosine':cosine(actual[a],zero[a]),
              'anchor_change_descent_norm':interval(norm(iv.sub(actual[a],zero[a])))}
           for a in ARMS}
    c_a=scale(iv.add(actual[ROW],actual[COLUMN]),.5)
    c_b=scale(iv.add(zero[ROW],zero[COLUMN]),.5)
    h_a=scale(iv.sub(actual[ROW],actual[COLUMN]),.5)
    h_b=scale(iv.sub(zero[ROW],zero[COLUMN]),.5)
    ratio=positive_ratio(norm(h_a),norm(h_b))
    return {
        'fit_questions':len(fin.indptr)-1,'fit_banks':len(embedding.banks),
        'candidate_occurrences':len(fin.base),'chart_width':selected.chart.basis.shape[1],
        'fit_radius':list(selected.chart.r),'fit_gadgets':gadgets,
        'e667_exact_scalar_identities':gadgets*fin.features.shape[1],
        'e667_gadgets_with_nonzero_diagonal_switch':nonzero,
        'e667_unweighted_mean_diagonal_switch_norm':interval(norm(diagonal)),
        'e667_unweighted_mean_chart_switch_norm':interval(norm(charted)),
        'saved_row_column_cosine':cosine(final_row,final_column),
        'saved_row_column_distance_over_fit_radius':
            relative_interval(norm(iv.sub(final_row,final_column)),selected.chart.r),
        'anchored':scheme(actual,selected.u,selected.chart.r),
        'shared_zero_baseline':scheme(zero,selected.u,selected.chart.r),
        'anchoring_comparison':cross|{'common_direction_cosine':cosine(c_a,c_b),
                                     'contrast_direction_cosine':cosine(h_a,h_b),
                                     'anchored_over_zero_contrast_norm':None if ratio is None else interval(ratio)},
        'responsibility_split':weight,'archived_fit_norm_intervals_replayed':True,
    }

"""Exact finite-dyadic midpoint ordering and exclusive-margin classification."""
from fractions import Fraction

import numpy as np


def need(ok,code):
    if not ok:
        raise ValueError(code)


def ticks(one,two):
    """Represent both binary64 fields in one exact, per-pair integer unit."""
    need(one.dtype==two.dtype==np.float64 and one.ndim==1 and one.shape==two.shape and one.size>0,
         'e455-aligned-two-score-fp64-lists')
    values=[float(v).as_integer_ratio() for field in (one,two) for v in field]
    exponent=max(d.bit_length()-1 for _,d in values)
    exact=[n<<(exponent-(d.bit_length()-1)) for n,d in values]
    mid=len(one)
    return exact[:mid],exact[mid:],exponent


def descending_and_group(delta):
    descending=sorted(range(len(delta)),key=lambda j:(-delta[j],j))
    ascending=sorted(range(len(delta)),key=lambda j:(delta[j],j))
    group=np.empty(len(delta),dtype=np.int32)
    previous=None
    g=-1
    for j in descending:
        if previous is None or delta[j]!=previous:
            g+=1
            previous=delta[j]
        group[j]=g
    return descending,ascending,group


def exact_deltas(one,two):
    left,right,exponent=ticks(one,two)
    return left,right,[u-v for u,v in zip(left,right,strict=True)],exponent


def projected_fields(scores,offsets):
    need(scores.ndim==2 and scores.dtype==np.float64 and np.isfinite(scores).all()
         and offsets.ndim==1 and offsets.dtype==np.int64 and len(offsets)%2==1 and len(offsets)>1
         and offsets[0]==0 and offsets[-1]==scores.shape[1] and np.all(np.diff(offsets)>0),
         'e455-original-sealed-full-score-geometry')
    grouped=np.empty(scores.shape,dtype=np.int32)
    order=np.empty(scores.shape,dtype=np.int32)
    for j in range(0,len(offsets)-1,2):
        a,b,c=offsets[j:j+3]
        need(b-a==c-b,'e455-shared-original-candidate-width')
        for i,s in enumerate(scores):
            _,_,delta,_=exact_deltas(s[a:b],s[b:c])
            d,u,group=descending_and_group(delta)
            order[i,a:b],order[i,b:c]=d,u
            grouped[i,a:b]=group
            grouped[i,b:c]=group
    return order,grouped


def rank_group_logits(groups,offsets):
    """Integer tie classes fully preserve the midpoint strict and stable order."""
    z=groups.astype(np.float64,copy=True)
    for a,b in zip(offsets[:-1:2],offsets[1::2],strict=True):
        z[:,a:b]*=-1.
    return z


def reference_limits(one,two,exclusive_a,exclusive_b):
    a,b=tuple(exclusive_a),tuple(exclusive_b)
    need(a and b and set(a).isdisjoint(b) and min(min(a),min(b))>=0 and max(max(a),max(b))<len(one),
         'e455-exact-assigned-exclusive-support-subsets')
    left,right,delta,exp=exact_deltas(one,two)
    first=min(left[i] for i in a)-max(left[i] for i in b)
    second=min(right[i] for i in b)-max(right[i] for i in a)
    original=min(first,second)
    gain=min(delta[i] for i in a)-max(delta[i] for i in b)
    need(gain>=2*original,'e455-common-bias-optimal-bottleneck-bound')
    return original,gain,exp


def finite_value(integer,exp):
    return float(Fraction(integer,1<<exp))


def classify_limits(scores,offsets,supports):
    names=('original_strict','direction_wrong','direction_tied','imbalance_original_zero','imbalance_original_negative',
           'original_limiting_tie','midpoint_strict')
    shape=(len(scores),(len(offsets)-1)//2)
    out={name:np.zeros(shape,dtype=np.float64) for name in names}
    raw=np.empty(shape,dtype=np.float64)
    mid=np.empty(shape,dtype=np.float64)
    for index in range(0,len(offsets)-1,2):
        a,b,c=offsets[index:index+3]
        left,right=map(set,supports[index:index+2])
        for mode,row in enumerate(scores):
            orig,dir2,exp=reference_limits(row[a:b],row[b:c],left-right,right-left)
            pos=(mode,index//2)
            case=('original_strict' if orig>0 else 'direction_wrong' if dir2<0 else 'direction_tied' if dir2==0
                  else 'imbalance_original_zero' if orig==0 else 'imbalance_original_negative')
            out[case][pos]=1.
            out['original_limiting_tie'][pos]=orig==0
            out['midpoint_strict'][pos]=dir2>0
            raw[pos],mid[pos]=finite_value(orig,exp),finite_value(dir2,exp+1)
    need(np.isfinite(raw).all() and np.isfinite(mid).all()
         and np.all(sum(out[k] for k in names[:5])==1)
         and np.all(out['original_strict']<=out['midpoint_strict'])
         and np.array_equal(out['midpoint_strict']-out['original_strict'],
                            out['imbalance_original_zero']+out['imbalance_original_negative']),
         'e455-exhaustive-exact-failure-partition')
    return out,raw,mid

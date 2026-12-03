"""Exact nearest-BF16 mean preserving stencils and bounded band census."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import ctypes as c
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path

import numpy as np

import ray_bf16_e655 as oracle
from renderer_e659 import MAX_BAND, shapes, signed_wide, verify


@lru_cache(maxsize=32768)
def brackets(h,d):
    a,b=oracle.unit_value(h),oracle.unit_value(d)
    s=a+b
    lo=oracle.VALUES[bisect_right(oracle.VALUES,s//2)-1]
    hi=oracle.VALUES[bisect_left(oracle.VALUES,-(-s//2))]
    if lo==hi:
        exact=oracle.interpolate(h,d,2)
        assert oracle.unit_value(exact)==lo
        return exact,exact,0,0
    dj,aj=s-2*lo,2*hi-s
    verify(dj>0 and aj>0 and (dj+aj)&(dj+aj-1)==0,'exact-dyadic-bracket-width')
    return oracle.FINITE_WORDS[lo],oracle.FINITE_WORDS[hi],dj,aj


def bits(p):
    exp=p.denominator.bit_length()-1
    num=p.numerator
    verify(exp>0 and p.denominator == 1<<exp and 0<num<p.denominator,'interior-dyadic-probability')
    while num:
        digit=num & -num
        yield exp-(digit.bit_length()-1)
        num-=digit


def binary_masks(thresholds):
    b=max((p.denominator.bit_length()-1 for p in thresholds),default=0)
    patterns=[0]*b
    for slot,p in enumerate(thresholds):
        mask=1<<slot
        for bit in bits(p):
            patterns[bit-1]|=mask
    merged={0:Q(1,1<<b)}
    for index,pattern in enumerate(patterns,1):
        merged[pattern]=merged.get(pattern,Q())+Q(1,1<<index)
    verify(sum(merged.values())==1 and all(weight>0 for weight in merged.values())
           and len(merged)<=b+1,'complete-positive-binary-weight-merging')
    return merged,b


def stencils(h,d,kind):
    cells=tuple(brackets(a,b) for a,b in zip(h,d,strict=True))
    needed=tuple(sorted({Q(dl,dl+du) for _,_,dl,du in cells if dl or du}))
    index={p:i for i,p in enumerate(needed)}
    locators=tuple(index[Q(dl,dl+du)] if dl or du else None for _,_,dl,du in cells)
    if kind=='threshold':
        widths=(0,*needed,1)
        variants=[(Q(b-a),sum(1<<i for i,p in enumerate(needed) if p>a))
                  for a,b in zip(widths[:-1],widths[1:],strict=True)]
    elif kind=='binary':
        variants=[(w,bits) for bits,w in binary_masks(needed)[0].items()]
    else:
        raise ValueError('require-prespecified-construction')
    return tuple((w,tuple(hi if i is not None and mask & (1<<i) else lo
                          for (lo,hi,_,_),i in zip(cells,locators,strict=True))) for w,mask in variants)


@dataclass(frozen=True)
class Band:
    raw: int
    expected_four: int
    at_upper_four: int
    switches: dict
    route: str

    def thresholds(self):
        return self.switches.keys()

    def radii(self):
        lane=sorted(self.switches)
        accumulated=self.at_upper_four
        maximum=accumulated
        weighted=Q()
        last=Q()
        per_bit=defaultdict(int)
        for p in lane:
            delta=self.switches[p]
            weighted+=(p-last)*accumulated
            accumulated+=delta
            verify(accumulated>=0,'nonnegative-threshold-support-radius')
            maximum=max(maximum,accumulated)
            for bit in bits(p):
                per_bit[bit]-=delta
            last=p
        weighted+=(1-last)*accumulated
        verify(weighted==self.expected_four,'exact-expected-threshold-radius')
        binary_weighted=Q(accumulated)
        binary_maximum=accumulated
        for bit,change in per_bit.items():
            binary_weighted+=Q(change,1<<bit)
            verify(accumulated+change>=0,'nonnegative-binary-support-radius')
            binary_maximum=max(binary_maximum,accumulated+change)
        verify(binary_weighted==self.expected_four,'exact-expected-binary-radius')
        return maximum,binary_maximum


def band_reference(h,d,budget):
    rows=defaultdict(int)
    raw=expected=upper=0
    for i,(a,b) in enumerate(zip(map(int,h),map(int,d),strict=True)):
        if i%256==0:
            budget.bound()
        delta=oracle.unit_value(b)-oracle.unit_value(a)
        raw+=delta**2
        lower,high,dl,du=brackets(a,b)
        if not (dl or du):
            continue
        verify(lower!=high and dl>0 and du>0,'strict-wide-consecutive-bf16-brackets')
        rows[Q(dl,dl+du)]+=dl*dl-du*du
        expected+=dl*du
        upper+=du*du
    return Band(raw,expected,upper,dict(rows),'wide-python')


class Worker:
    def __init__(self,library):
        self.lib=c.CDLL(str(Path(library).resolve(strict=True)))
        pointer=c.c_void_p
        self.lib.e662_band.argtypes=[pointer,pointer,c.c_size_t,pointer,pointer,c.POINTER(c.c_size_t)]
        self.lib.e662_band.restype=c.c_int
        self.rows=np.empty((MAX_BAND,3),dtype='<u8')
        self.moments=np.empty((3,2),dtype='<u8')

    def band(self,h,d,budget):
        shapes(h,d,None)
        budget.bound()
        n=c.c_size_t()
        base=self.lib.e662_band(h.ctypes.data,d.ctypes.data,len(h),self.rows.ctypes.data,
                                self.moments.ctypes.data,c.byref(n))
        if base==-1:
            budget.record_wide()
            return band_reference(h,d,budget)
        verify(base>=0 and n.value<=len(h),'compiled-nearest-bracket-audit')
        switches={}
        for encoded,low,high in self.rows[:n.value]:
            key=int(encoded)
            p=Q(key>>6,1<<(key&63))
            verify(p not in switches and 0<p<1,'unique-exact-compiled-thresholds')
            switches[p]=signed_wide(low,high)
        numbers=tuple(signed_wide(*m)<<(2*base) for m in self.moments)
        # Normalize all compiled and wide moments to the same global BF16 unit.
        return Band(*numbers,{p:change<<(2*base) for p,change in switches.items()},'common-cxx')

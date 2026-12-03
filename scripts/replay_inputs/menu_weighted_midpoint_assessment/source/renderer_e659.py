"""Bounded exact E655 BF16 band rendering. Inputs and outputs are private buffers."""

from bisect import bisect_left, bisect_right
import ctypes as c
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from time import monotonic

import numpy as np

import ray_bf16_e655 as oracle

MAX_BAND = 7 * 4096
DOSES = (1, 2, 3)
COLLISIONS = tuple(combinations(range(5), 2))
BANDS = oracle.BANDS


class Stop(ValueError):
    pass


def verify(ok, label):
    if not ok:
        raise Stop('e659-' + label)


@dataclass
class Budget:
    seconds: float
    max_fallback_bands: int
    start: float = 0.
    fallback_bands: int = 0

    def __post_init__(self):
        verify(0 < self.seconds <= 1440 and 0 <= self.max_fallback_bands <= 4096 and
               self.start == self.fallback_bands == 0, 'registered-render-budget')
        self.start = monotonic()

    def bound(self):
        verify(monotonic() - self.start < self.seconds, 'bounded-render-time')

    def record_wide(self):
        self.fallback_bands += 1
        verify(self.fallback_bands <= self.max_fallback_bands, 'bounded-wide-exponent-band-count')


@dataclass(frozen=True)
class ExactBand:
    base: int
    numbers: tuple[int, ...]
    flags: tuple[int, ...]
    route: str
    balanced: bool

    def evidence(self):
        raw = self.numbers[0]
        dot = self.numbers[1:10:3]
        squared = self.numbers[2:10:3]
        error = self.numbers[3:10:3]
        jitter = self.numbers[10]
        verify(raw >= 0 and all(x >= 0 for x in (*squared, *error, jitter)),
               'nonnegative-exact-moments')
        if raw == 0:
            verify(not any(self.numbers), 'real-zero-band-no-real-edit')
            return {'ray_qualified': False, 'balanced_qualified': False, 'zero': True,
                    'signed_zero_only': bool(self.flags[0]), 'endpoint_signed_zero_differences':self.flags[0],
                    'endpoint_fallback_coordinates': self.flags[1],
                    'negative_zero_interior_words': self.flags[2], 'collision_mask': self.flags[3]}
        normal_numerator = tuple(dd*raw-ddot*ddot for dd, ddot in zip(squared,dot,strict=True))
        verify(all(nn >= 0 for nn in normal_numerator), 'exact-nonnegative-orthogonal-variance')
        for k, ddot, nn, err in zip(DOSES,dot,normal_numerator,error,strict=True):
            verify(raw*err == (4*ddot-k*raw)**2+16*nn, 'exact-dose-orthogonal-decomposition')
        return {'ray_qualified': 0 < dot[0] < dot[1] < dot[2] < raw and all(25*e<=raw for e in error),
                'balanced_qualified': self.balanced and 64*jitter<=raw,
                'zero':False, 'signed_zero_only':False, 'endpoint_signed_zero_differences':self.flags[0],
                'endpoint_fallback_coordinates':self.flags[1],
                'negative_zero_interior_words':self.flags[2], 'collision_mask':self.flags[3],
                'tau':tuple(Fraction(d,raw) for d in dot),
                'point_relative_square':tuple(Fraction(e,16*raw) for e in error),
                'orthogonal_relative_square':tuple(Fraction(nn,raw*raw) for nn in normal_numerator),
                'relative_jitter_square':Fraction(jitter,4*raw) if self.balanced else None}


def signed_wide(lo,hi):
    value=int(lo)+(int(hi)<<64)
    return value if value < 2**127 else value-2**128


def shapes(h,d,sign):
    verify(type(h) is type(d) is np.ndarray and h.dtype == d.dtype == np.dtype('<u2') and
           h.ndim == d.ndim == 1 and h.flags.c_contiguous and d.flags.c_contiguous and
           1 <= len(h) == len(d) <= MAX_BAND, 'bounded-exact-bf16-shape')
    if sign is not None:
        verify(type(sign) is np.ndarray and sign.dtype == np.dtype('u1') and sign.shape == h.shape and
               sign.flags.c_contiguous, 'matched-polarity-shape')


def rounding_cell(out,h,d,k):
    if h == d:
        return out == h
    # A different search rule from the oracle: test an issued word's neighboring rounding cell.
    target=(4-k)*oracle.unit_value(h)+k*oracle.unit_value(d)
    word=oracle.unit_value(out)
    if word == 0 and out != (0x8000 if target<0 else 0):
        return False
    if 4*word == target:
        return True
    i=bisect_left(oracle.VALUES,word)
    step=1 if target > 4*word else -1
    if not 0<=i+step<len(oracle.VALUES):
        return False
    neighbor = oracle.VALUES[i+step]
    err, alternative=abs(target-4*word),abs(target-4*neighbor)
    return err<alternative or (err==alternative and out&1==0)


def tighter_pair(x,y):
    # Independent single-sided search frontier. Check all band rectangles above the claimed lower member.
    total=x+y
    hi=total//2
    lo=x+1
    if lo>hi:
        return False
    beg=bisect_left(oracle.MAXIMA,lo)
    for a,b,sx in BANDS[beg:bisect_right(oracle.MINIMA,hi)]:
        a,b=max(a,lo),min(b,hi)
        lower,upper=total-b,total-a
        right=bisect_left(oracle.MAXIMA,lower)
        for c,d,sy in BANDS[right:bisect_right(oracle.MINIMA,upper)]:
            # Choose the first feasible residue, starting from the lower rather than upper bound.
            if total%min(sx,sy):
                continue
            left,right_bound=max(a,total-d),min(b,total-c)
            residue=total%sy if sy>sx else 0
            if left+(residue-left)%max(sx,sy)<=right_bound:
                return True
    return False


@lru_cache(maxsize=32768)
def ray_words(h,d):
    return tuple(oracle.interpolate(h,d,k) for k in DOSES)


@lru_cache(maxsize=32768)
def pair_words(h,d):
    return oracle.midpoint_pair(h,d)


@lru_cache(maxsize=32768)
def validate_wide_words(h,d,r,q,p):
    a,b=map(oracle.unit_value,(h,d))
    verify(all(rounding_cell(word,h,d,k) for word,k in zip(r,DOSES,strict=True)),
           'wide-reference-rounding-cell')
    if q is not None:
        if a==b:
            verify((q,p)==(h,d), 'wide-signed-zero-pair-preservation')
        else:
            x,y=map(oracle.unit_value,(q,p))
            verify(min(a,b)<=x<=y<=max(a,b) and x+y==a+b and not tighter_pair(x,y),
                   'wide-nearest-balanced-complement')
            def bits(v):
                return h if v==a else d if v==b else oracle.FINITE_WORDS[v]
            verify((q,p)==(bits(x),bits(y)), 'wide-exact-complement-sign-bits')
    return True


def render_wide(h,d,sign,budget):
    count=len(h)
    out=np.empty((3 if sign is None else 5,count),dtype='<u2')
    for i,(a,b) in enumerate(zip(map(int,h),map(int,d),strict=True)):
        if i%256==0:
            budget.bound()
        out[:3,i]=ray_words(a,b)
        if sign is not None:
            bit=int(sign[i])
            verify(bit in (0,1),'wide-exact-polarity-bit')
            x,y=pair_words(a,b)
            out[3:,i]=(y,x) if bit else (x,y)
    return out


def audit_wide(h,d,sign,out,budget):
    sums=[0]*11
    flags=[0]*4
    for i,(a,b) in enumerate(zip(map(int,h),map(int,d),strict=True)):
        if i%256==0:
            budget.bound()
        r=tuple(map(int,out[:3,i]))
        pair=(None,None)
        if sign is not None:
            bit=int(sign[i])
            verify(bit in (0,1),'wide-exact-polarity-bit')
            pair=(int(out[3+bit,i]),int(out[4-bit,i]))
        validate_wide_words(a,b,r,*pair)
        x,y=map(oracle.unit_value,(a,b))
        u=y-x
        sums[0]+=u*u
        flags[0]+=int(x==y and a!=b)
        for t,w in enumerate(r,1):
            offset=3*t-2
            delta=oracle.unit_value(w)-x
            sums[offset]+=delta*u
            sums[offset+1]+=delta**2
            sums[offset+2]+=(4*delta-t*u)**2
            flags[2]+=int(w==0x8000)
        if sign is not None:
            left,right=map(oracle.unit_value,pair)
            sums[10]+=(right-left)**2
            flags[1]+=int(x!=y and left==min(x,y) and right==max(x,y))
    ray=(h,*out[:3],d)
    flags[3]=sum((1<<i) for i,(a,b) in enumerate(COLLISIONS) if np.array_equal(ray[a],ray[b]))
    return ExactBand(0,tuple(sums),tuple(flags),'wide-python',sign is not None)


class Worker:
    def __init__(self,library):
        self.lib=c.CDLL(str(Path(library).resolve(strict=True)))
        point = c.c_void_p
        args = [point, point, point, c.c_size_t, c.c_int, point]
        self.lib.e659_render.argtypes=args
        self.lib.e659_audit.argtypes=[*args,point,point]
        self.lib.e659_render.restype=self.lib.e659_audit.restype=c.c_int

    def render(self,h,d,sign,budget):
        shapes(h,d,sign)
        budget.bound()
        out=np.empty((3 if sign is None else 5,len(h)),dtype='<u2')
        args=(h.ctypes.data,d.ctypes.data,None if sign is None else sign.ctypes.data,len(h),sign is not None)
        base=self.lib.e659_render(*args,out.ctypes.data)
        if base == -1:
            budget.record_wide()
            return render_wide(h,d,sign,budget)
        verify(base >= 0,'strict-integer-rendering')
        return out

    def audit(self,h,d,sign,out,budget):
        shapes(h,d,sign)
        verify(type(out) is np.ndarray and out.flags.c_contiguous and out.dtype==h.dtype and
               out.shape==(3 if sign is None else 5,len(h)), 'issued-rectangle-exact-shape')
        budget.bound()
        numbers=np.empty((11,2),dtype='<u8')
        flags=np.empty(4,dtype='<u8')
        base=self.lib.e659_audit(h.ctypes.data,d.ctypes.data,None if sign is None else sign.ctypes.data,len(h),
                                 sign is not None,out.ctypes.data,numbers.ctypes.data,flags.ctypes.data)
        if base == -1:
            return audit_wide(h,d,sign,out,budget)
        verify(base >= 0,'independent-exact-represented-audit')
        return ExactBand(base,tuple(signed_wide(*lane) for lane in numbers),
                         tuple(map(int,flags)),'common-cxx',sign is not None)

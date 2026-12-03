"""Source-only generated feasibility of a common source-column BF16 displacement."""

from dataclasses import dataclass
from math import isqrt

import numpy as np

import equal_dose_e638 as base


DEN, TARGETS, CENTERS = base.DEN, base.TARGET_PERCENTS, base.CENTERS


def delta_inner(a, b, c, d):
    """Exact inner product of the differences (a−b), (c−d)."""
    inner = base.exact_inner
    return inner(a,c)-inner(a,d)-inner(b,c)+inner(b,d)


@dataclass(frozen=True)
class Issued:
    words: np.ndarray
    squared: int
    intended_inner: int


@dataclass(frozen=True)
class Column:
    alpha: int
    issued: tuple[Issued, Issued]
    chord_squared: int


@dataclass(frozen=True)
class Pair:
    status: str
    raw_squared: tuple[int,int]
    target_squared: int
    target_percent: int | None
    columns: tuple[Column,Column]
    evaluations: int
    searches: int


class Transport:
    def __init__(self, hosts, source_host, source_donor, source_squared):
        self.h = hosts
        self.h32 = tuple(base.expand(h) for h in hosts)
        self.hp = tuple(map(base.parts, hosts))
        self.old_source = base.parts(source_host)
        self.new_source = base.parts(source_donor)
        self.raw = source_squared
        with np.errstate(over='ignore', invalid='ignore'):
            self.delta = np.subtract(base.expand(source_donor), base.expand(source_host), dtype=np.float32)
        base.need(np.isfinite(self.delta).all(), 'nonfinite-source-fp32-direction')
        self.calls = 0

    def render(self, scale):
        base.need(type(scale) is int and 0 <= scale <= DEN, 'one-column-scale-never-extrapolates')
        self.calls += 1
        if scale == 0:
            return Column(0, tuple(Issued(h,0,0) for h in self.h), 0)
        with np.errstate(over='ignore', invalid='ignore'):
            displacement = np.multiply(self.delta, np.float32(scale/DEN), dtype=np.float32)
            out = tuple(base.round16(np.add(h, displacement, dtype=np.float32)) for h in self.h32)
        if any(x is None for x in out):
            return None
        projected = tuple(map(base.parts, out))
        writes = tuple(Issued(z, base.exact_squared(v,h), delta_inner(v,h,self.new_source,self.old_source))
                       for z,v,h in zip(out,projected,self.hp,strict=True))
        cross = delta_inner(projected[0],self.hp[0],projected[1],self.hp[1])
        chord = sum(x.squared for x in writes)-2*cross
        base.need(chord >= 0 and all(x.squared >= 0 for x in writes), 'exact-nonnegative-crossed-norms')
        return Column(scale,writes,chord)

    @staticmethod
    def bounded(write, target):
        return write is not None and all(cell.squared <= target for cell in write.issued)

    def accepted(self, write, target):
        return (self.bounded(write, target) and 25*write.chord_squared <= target
                and all(0 < cell.squared and 10000*target <= 10201*cell.squared
                        and cell.intended_inner > 0
                        and 2500*cell.intended_inner**2 >= 2401*self.raw*cell.squared for cell in write.issued))

    def seek(self, target):
        ideal = isqrt((target*DEN**2)//self.raw)
        proposals = tuple(dict.fromkeys(min(DEN,(ideal*k+500)//1000) for k in CENTERS))
        cache = {}

        def get(scale):
            if scale not in cache:
                cache[scale] = self.render(scale)
            return cache[scale]

        for scale in proposals:
            trial = get(scale)
            if self.accepted(trial,target):
                return trial, False
        lo,hi = 0,DEN+1
        while hi-lo > 1:
            mid = (lo+hi)//2
            if self.bounded(get(mid),target):
                lo = mid
            else:
                hi = mid
        trial = get(lo)
        return (trial if self.accepted(trial,target) else None), True


def four_way(hosts, donors):
    base.need(len(hosts) == len(donors) == 2, 'complete-two-host-two-source-cross')
    for row in (*hosts,*donors):
        base.check_words(row)
    base.need(len({len(x) for x in (*hosts,*donors)}) == 1, 'same-absolute-channel-axes')
    raw = tuple(base.exact_squared(base.parts(d),base.parts(h)) for h,d in zip(hosts,donors,strict=True))
    cap = min(raw)
    noop = Column(0,tuple(Issued(h,0,0) for h in hosts),0)
    if not cap:
        base.need(all(n > 0 or np.array_equal(h,d) for n,h,d in zip(raw,hosts,donors,strict=True)),
                  'zero-original-signed-bits-mismatch')
        return Pair('zero-original-cap',raw,0,None,(noop,noop),0,0)
    sources = tuple(Transport(hosts,h,d,n) for h,d,n in zip(hosts,donors,raw,strict=True))
    searches = 0
    tried = set()
    for pct in TARGETS:
        target = cap*pct**2//10000
        if not target or target in tried:
            continue
        tried.add(target)
        selected = []
        for source in sources:
            rendered, fallback = source.seek(target)
            searches += fallback
            if rendered is None:
                break
            selected.append(rendered)
        if len(selected) == 2:
            all_norms = tuple(cell.squared for j in selected for cell in j.issued)
            base.need(10000*max(all_norms) <= 10201*min(all_norms) and max(all_norms) <= cap,
                      'strict-all-four-issued-norm-bound')
            return Pair('matched-positive',raw,target,pct,tuple(selected),sum(s.calls for s in sources),searches)
    return Pair('renderer-miss',raw,cap,None,(noop,noop),sum(s.calls for s in sources),searches)

"""Freeze and independently verify E649's crossed BF16 recipient writes."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import isfinite, ldexp, sqrt

import numpy as np

import cross_bf16_e649 as match
import equal_dose_e638 as arithmetic
import represented_e632 as old


LAYOUTS, BATCH, ROLES = old.LAYOUTS, old.BATCH, old.ROLES
BANDS, WIDTH, HIDDEN = old.BANDS, old.WIDTH, old.HIDDEN
POSITIONS = old.POSITIONS
ROWS = BANDS['early'] + BANDS['late']
STRATA = tuple(''.join(map(str,x)) for x in product((0,1),repeat=3))
DOMAIN = 'kam-e654-family-source-v1'
STATUS = {'matched-positive':'matched_positive_pairs','zero-original-cap':'zero_original_cap_pairs',
          'renderer-miss':'renderer_miss_pairs'}
NANO = 1_000_000_000
METRICS = ('original_source_norm','issued_norm','alpha','direction_cosine','radial_dot')


class Stop(ValueError):
    """Typed E654 preparation or certification stop."""


def need(ok, code):
    if not ok:
        raise Stop('e654-'+code)


def ordinal_digest(tag, role, i):
    return sha256(f'{DOMAIN}|{tag}|{role}|{i}'.encode('ascii')).hexdigest()


def source_roster(role):
    n = ROLES[role]
    ranked = sorted(range(n),key=lambda i:(ordinal_digest('cell',role,i),i))
    strata = {i:STRATA[j//(n//8)] for j,i in enumerate(ranked)}
    return tuple(ordinal_digest('family',role,i) for i in range(n)),tuple(strata[i] for i in range(n))


def counters():
    return dict.fromkeys(('pairs_total',*STATUS.values()),0)


class Moment:
    def __init__(self):
        self.count,self.sum,self.lo,self.hi = 0,0.,None,None

    def add(self,x):
        need(isfinite(x), 'finite-aggregate-moment')
        self.count += 1
        self.sum += x
        self.lo = x if self.lo is None else min(self.lo,x)
        self.hi = x if self.hi is None else max(self.hi,x)

    def safe(self):
        return {'count':self.count,'min':self.lo,'mean':self.sum/self.count if self.count else None,'max':self.hi}


def norm(squared):
    return ldexp(sqrt(squared),-133)


def verify_column(col,hosts,donors,hparts,dparts,raw,j,target):
    # One render call rebuilds both recipient vectors from the same source direction
    # and scalar. The independent integer calculation below checks their geometry.
    replay = match.Transport(hosts,hosts[j],donors[j],raw[j]).render(col.alpha)
    need(replay is not None and 0 < col.alpha <= match.DEN and len(col.issued) == 2
         and all(np.array_equal(a.words,b.words) for a,b in zip(replay.issued,col.issued,strict=True)),
         'both-recipients-replayed-at-one-common-source-alpha')
    words = tuple(arithmetic.parts(x.words) for x in col.issued)
    geom = []
    for r,issued in enumerate(col.issued):
        e = arithmetic.exact_squared(words[r],hparts[r])
        dot = match.delta_inner(words[r],hparts[r],dparts[j],hparts[j])
        radial = arithmetic.exact_inner(hparts[r],words[r])-arithmetic.exact_inner(hparts[r],hparts[r])
        need(0 < e <= target and 10000*target <= 10201*e and issued.squared == e
             and dot > 0 and dot == issued.intended_inner and 2500*dot**2 >= 2401*raw[j]*e
             and dot**2 <= raw[j]*e, 'exact-four-way-target-and-intended-cosine')
        geom.append((e,NANO*dot**2//(raw[j]*e),sqrt(dot**2/(raw[j]*e)),ldexp(float(radial),-266)))
    paired_dot = match.delta_inner(words[0],hparts[0],words[1],hparts[1])
    square = geom[0][0]+geom[1][0]-2*paired_dot
    need(0 <= square == col.chord_squared and 25*square <= target, 'exact-cross-recipient-chord-at-common-dose')
    return tuple(geom),(NANO*square+target-1)//target


class Audit:
    def __init__(self):
        self.total=counters()
        self.by_coordinate={str(i):counters() for i in ROWS}
        self.by_stratum={s:counters() for s in STRATA}
        self.targets=dict.fromkeys(map(str,match.TARGETS),0)
        self.cells={f'{r}:{p}':{j:{metric:Moment() for metric in METRICS} for j in LAYOUTS}
                    for r,p in product(LAYOUTS,POSITIONS)}
        self.ratio=self.chord=self.cosine=None
        self.evaluations=self.searches=self.families_seen=0
        self.similarity=dict.fromkeys(('defined_groups','positive_high_cosine_groups','negative_high_cosine_groups',
                                       'undefined_original_zero_groups'),0)
        self.cohort=sha256()
        self.stratum_order=sha256()

    def begin(self,role,family,stratum,hosts):
        need(stratum in STRATA,'ordered-opaque-source-stratum')
        self.families_seen += 1
        self.stratum_order.update((stratum+'\n').encode('ascii'))
        self.cohort.update(f'{role}|{family}|{stratum}\n'.encode('ascii'))
        self.cohort.update(memoryview(hosts))

    def add(self,outcome,hosts,donors,coordinate,stratum,view):
        tag=STATUS.get(outcome.status)
        need(tag is not None and coordinate in ROWS and stratum in STRATA and 0 <= view < BATCH,
             'complete-ordered-crossed-pair')
        for table in (self.total,self.by_coordinate[str(coordinate)],self.by_stratum[stratum]):
            table['pairs_total'] += 1
            table[tag] += 1
        need(len(outcome.columns) == 2 and all(len(c.issued) == 2 for c in outcome.columns),
             'exact-two-source-two-recipient-rectangle')
        h,d = tuple(map(arithmetic.parts,hosts)),tuple(map(arithmetic.parts,donors))
        original=tuple(arithmetic.exact_squared(b,a) for a,b in zip(h,d,strict=True))
        need(original == outcome.raw_squared,'exact-original-source-dose-census')
        cap=min(original)
        if cap:
            similarity=match.delta_inner(d[0],h[0],d[1],h[1])
            self.similarity['defined_groups'] += 1
            if 400*similarity**2 > 361*original[0]*original[1]:
                key='positive_high_cosine_groups' if similarity > 0 else 'negative_high_cosine_groups'
                self.similarity[key] += 1
        else:
            need(all(e>0 or np.array_equal(hp,dp) for e,hp,dp in zip(original,hosts,donors,strict=True)),
                 'zero-original-source-requires-identical-host-and-donor-bits')
            self.similarity['undefined_original_zero_groups'] += 1
        self.evaluations += outcome.evaluations
        self.searches += outcome.searches
        self.cohort.update(f'{coordinate}|{stratum}|{view}|{outcome.status}|{outcome.target_percent}\n'.encode('ascii'))
        matched=tag == 'matched_positive_pairs'
        if matched:
            pct,target = outcome.target_percent,outcome.target_squared
            need(pct in match.TARGETS and 0 < target == (cap*pct**2)//10000,'exact-four-way-common-target')
            energies=[cell.squared for col in outcome.columns for cell in col.issued]
            lo,hi=min(energies),max(energies)
            need(0 < lo <= hi <= target <= cap and 10000*hi <= 10201*lo,'exact-crossed-four-way-norm-ratio')
            ratio=(NANO*hi+lo-1)//lo
            self.ratio=ratio if self.ratio is None else max(self.ratio,ratio)
            self.targets[str(pct)] += 1
        else:
            need(outcome.target_percent is None and (cap == 0) == (tag == 'zero_original_cap_pairs')
                 and outcome.target_squared == cap,'typed-all-four-noop-cap')
        position='early' if coordinate <= 51 else 'late'
        for j,(source,column) in enumerate(zip(LAYOUTS,outcome.columns,strict=True)):
            self.cohort.update(column.alpha.to_bytes(4,'little'))
            if matched:
                verified,chord=verify_column(column,hosts,donors,h,d,original,j,target)
                self.chord=chord if self.chord is None else max(self.chord,chord)
            else:
                need(column.alpha == 0 and column.chord_squared == 0,'common-zero-alpha-for-unmatched-column')
            for r,(layout,cell) in enumerate(zip(LAYOUTS,column.issued,strict=True)):
                moments=self.cells[f'{layout}:{position}'][source]
                moments['original_source_norm'].add(norm(original[j]))
                moments['issued_norm'].add(norm(cell.squared))
                moments['alpha'].add(column.alpha/match.DEN)
                if matched:
                    _,cos_sq,cosine,radial=verified[r]
                    self.cosine=cos_sq if self.cosine is None else min(self.cosine,cos_sq)
                    moments['direction_cosine'].add(cosine)
                    moments['radial_dot'].add(radial)
                else:
                    need(cell.squared == cell.intended_inner == 0 and np.array_equal(cell.words,hosts[r]),
                         'all-four-issued-original-host-bits-on-miss')
                    moments['radial_dot'].add(0.)
                self.cohort.update(cell.words.tobytes())

    def seal(self,families):
        need(families in ROLES.values() and self.families_seen == families and self.total['pairs_total'] == families*112
             and all(v['pairs_total'] == families*8 for v in self.by_coordinate.values())
             and all(v['pairs_total'] == families//8*112 for v in self.by_stratum.values()),
             'complete-coordinate-and-stratum-counts')
        need(all(row['pairs_total'] == sum(row[k] for k in STATUS.values())
                 for row in (self.total,*self.by_coordinate.values(),*self.by_stratum.values()))
             and all(sum(row[k] for row in scope.values()) == self.total[k]
                     for scope in (self.by_coordinate,self.by_stratum) for k in self.total),
             'exact-matched-zero-miss-partitions')
        positive=self.total['matched_positive_pairs']
        need(positive == sum(self.targets.values()) and all((x is None) == (positive == 0)
                                                              for x in (self.ratio,self.cosine,self.chord)),
             'exact-positive-match-denominators')
        if positive:
            need(NANO <= self.ratio <= 1_020_100_000 and 960_400_000 <= self.cosine <= NANO
                 and 0 <= self.chord <= 40_000_000,'exact-outward-dose-angle-chord-envelopes')
        coord=all(100*v['matched_positive_pairs'] >= 95*v['pairs_total'] for v in self.by_coordinate.values())
        strata=all(100*v['matched_positive_pairs'] >= 90*v['pairs_total'] for v in self.by_stratum.values())
        need(self.similarity['defined_groups']+self.similarity['undefined_original_zero_groups'] == self.total['pairs_total']
             and self.similarity['undefined_original_zero_groups'] == self.total['zero_original_cap_pairs'],
             'complete-original-source-angle-denominator')
        lanes={}
        for key,metrics in self.cells.items():
            r,p=key.split(':')
            sources={j:{name:m.safe() for name,m in rows.items()} for j,rows in metrics.items()}
            matches=sum(self.by_coordinate[str(i)]['matched_positive_pairs'] for i in BANDS[p])
            need(all(v['count'] == (matches if name == 'direction_cosine' else 56*families)
                     for stats in sources.values() for name,v in stats.items()),'complete-source-moment-denominators')
            lanes[key]={'layout':r,'position':p,'fragment':'menu' if r==p else 'neutral',
                        'rows_per_source':56*families,'sources':sources}
        return self.total | {'by_absolute_coordinate':self.by_coordinate,'by_source_stratum':self.by_stratum,
                             'target_percent_counts':self.targets,'by_layout_position':lanes,
                             'source_stratum_order_sha256':self.stratum_order.hexdigest(),'cohort_sha256':self.cohort.hexdigest(),
                             'renderer_evaluations':self.evaluations,'fallback_direction_searches':self.searches,
                             'source_direction_similarity':self.similarity,
                             'engagement':{'minimum_coordinate_fraction':[95,100],'minimum_stratum_fraction':[90,100],
                                           'each_coordinate_pass':coord,'each_stratum_pass':strata,'pass':coord and strata},
                             'checks':{'matched_issued_writes':4*positive,
                                       'simultaneous_noop_issued_writes':4*(self.total['pairs_total']-positive),
                                       'maximum_cross_ratio_squared_ceiling_1e9':self.ratio,
                                       'minimum_direction_cosine_squared_floor_1e9':self.cosine,
                                       'maximum_same_source_chord_over_target_squared_ceiling_1e9':self.chord,
                                       'same_source_alpha_shared_across_recipients':True,
                                       'all_exact_issued_writes_rechecked_before_scoring':True}}


@dataclass(frozen=True)
class Prepared:
    role:str
    family:str
    hosts:np.ndarray
    issued:np.ndarray

    def operands(self,layout,position,source):
        need(type(layout) is int and 0 <= layout < 2 and position in BANDS
             and source in (*LAYOUTS,'same-world'),'registered-crossed-band-action')
        host=self.hosts[layout]
        start=POSITIONS.index(position)*7
        selected=np.take(host,BANDS[position],axis=1) if source == 'same-world' else self.issued[layout,LAYOUTS.index(source),:,start:start+7]
        return host,np.ascontiguousarray(selected)


def prepare(role,family,captures,stratum,audit,bound):
    need(type(captures) is np.ndarray and captures.shape == (2,*old.FULL_SHAPE) and old.finite_bf16(captures),
         'complete-two-layout-finite-bf16-capture')
    shaped=captures.reshape(2,2,2,2,WIDTH,HIDDEN)
    need(np.array_equal(shaped[:,:,0,:,:old.QUERY_START],shaped[:,:,1,:,:old.QUERY_START]),'cross-query-prefix-bits')
    need(np.array_equal(shaped[0,:,:,:,:ROWS[0]],shaped[1,:,:,:,:ROWS[0]]),'cross-layout-prefix-bits')
    hosts=np.array(captures,dtype='<u2',order='C',copy=True)
    issued=np.empty((2,2,BATCH,len(ROWS),HIDDEN),dtype='<u2')
    audit.begin(role,family,stratum,hosts)
    for local,position in enumerate(ROWS):
        bound()
        for view in range(BATCH):
            both=tuple(hosts[r,view,position] for r in range(2))
            donors=tuple(hosts[r,view^1,position] for r in range(2))
            result=match.four_way(both,donors)
            audit.add(result,both,donors,position,stratum,view)
            for j,col in enumerate(result.columns):
                for r,row in enumerate(col.issued):
                    issued[r,j,view,local]=row.words
    bound()
    hosts.flags.writeable=issued.flags.writeable=False
    return Prepared(role,family,hosts,issued)

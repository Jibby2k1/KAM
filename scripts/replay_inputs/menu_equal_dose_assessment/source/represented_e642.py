"""Prepare, independently recheck, and seal matched E638 BF16 writes."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from math import isfinite, ldexp, sqrt

import numpy as np

import equal_dose_e638 as match
import represented_e632 as e632


POSITIONS = e632.POSITIONS
LAYOUTS = e632.LAYOUTS
BATCH = e632.BATCH
ROLES = e632.ROLES
BANDS = e632.BANDS
HIDDEN = e632.HIDDEN
WIDTH = e632.WIDTH
FULL_SHAPE = e632.FULL_SHAPE
QUERY_START = e632.QUERY_START
PHYSICAL_ARMS = e632.TREATMENTS
ROWS = BANDS['early'] + BANDS['late']
STRATA = tuple(''.join(map(str, c)) for c in product((0, 1), repeat=3))
DOMAIN = 'kam-e638-family-source-v1'
STATUS = {'matched-positive': 'matched_positive_pairs', 'zero-original-cap': 'zero_original_cap_pairs',
          'no-admitted-prespecified-match': 'renderer_miss_pairs'}
NANO = 1_000_000_000
METRICS = ('original_active_norm', 'issued_norm', 'alpha', 'direction_cosine', 'radial_dot')


class Stop(ValueError):
    pass


def need(ok, code):
    if not ok:
        raise Stop('e642-'+code)


def ordinal_digest(tag, role, ordinal):
    return sha256(f'{DOMAIN}|{tag}|{role}|{ordinal}'.encode('ascii')).hexdigest()


def source_roster(role):
    n = ROLES[role]
    members = sorted(range(n), key=lambda i: (ordinal_digest('cell', role, i), i))
    for_ordinal = {i: STRATA[rank//(n//8)] for rank, i in enumerate(members)}
    return tuple(ordinal_digest('family', role, i) for i in range(n)), tuple(for_ordinal[i] for i in range(n))


def counters():
    return dict.fromkeys(('pairs_total', *STATUS.values()), 0)


class Moment:
    def __init__(self):
        self.n, self.total, self.lo, self.hi = 0, 0.0, None, None

    def add(self, x):
        need(isfinite(x), 'finite-represented-aggregate-moment')
        self.lo = x if self.lo is None else min(self.lo, x)
        self.hi = x if self.hi is None else max(self.hi, x)
        self.n += 1
        self.total += x

    def safe(self):
        return {'count': self.n, 'min': self.lo, 'mean': self.total/self.n if self.n else None, 'max': self.hi}


def as_norm(squared):
    return ldexp(sqrt(squared), -133)


def exact_issued(row, h, d, mapping, raw):
    ray = match.Ray(h, d, mapping)
    value = ray.at(row.alpha)
    need(value is not None and value.squared == row.squared and np.array_equal(value.words, row.words),
         'exact-forward-issue-bits-replay-from-fixed-downscale')
    hz, wz = match.parts(h), match.parts(row.words)
    # This separately computes the direction and radial effects on the exact
    # represented endpoints after rebuilding the committed single-ray write.
    old_donor, old_host = match.parts(d), hz
    if mapping is not None:
        order, signs = mapping
        old_donor = old_donor[0][order]*signs, old_donor[1][order]
        old_host = old_host[0][order]*signs, old_host[1][order]
    exact = match.exact_inner
    along = exact(wz, old_donor)-exact(wz, old_host)-exact(hz, old_donor)+exact(hz, old_host)
    radial = exact(hz, wz)-exact(hz, hz)
    need(0 < row.alpha <= match.DEN and row.squared > 0 and along > 0
         and 2500*along**2 >= 2401*row.squared*raw, 'exact-issued-alignment-and-downscale')
    left, right = along**2, row.squared*raw
    need(left <= right, 'exact-angular-cauchy-bound')
    return (NANO*left)//right, sqrt(left/right), ldexp(float(radial), -266)


class Audit:
    def __init__(self):
        self.total = counters()
        self.by_coordinate = {str(i): counters() for i in ROWS}
        self.by_stratum = {name: counters() for name in STRATA}
        self.targets = dict.fromkeys(map(str, match.TARGET_PERCENTS), 0)
        self.cells = {f'{layout}:{position}': {arm: {metric: Moment() for metric in METRICS} for arm in PHYSICAL_ARMS}
                      for layout, position in product(LAYOUTS, POSITIONS)}
        self.cut_max = self.cos_min = None
        self.calls = self.searches = 0
        self.commitment = sha256()
        self.stratum_order = sha256()
        self.families_seen = 0

    def begin_family(self, role, family, stratum, hosts):
        need(stratum in STRATA, 'ordered-opaque-source-stratum')
        self.stratum_order.update((stratum+'\n').encode('ascii'))
        self.families_seen += 1
        self.commitment.update(f'{role}|{family}|{stratum}\n'.encode('ascii'))
        self.commitment.update(memoryview(hosts))

    def add(self, outcome, hosts, donors, maps, coordinate, stratum, view):
        key = STATUS.get(outcome.status)
        need(key is not None and coordinate in ROWS and stratum in STRATA and 0 <= view < BATCH,
             'complete-ordered-paired-application-event')
        for table in (self.total, self.by_coordinate[str(coordinate)], self.by_stratum[stratum]):
            table['pairs_total'] += 1
            table[key] += 1
        exact_raw = tuple(match.exact_squared(match.parts(d), match.parts(h))
                          for h, d in zip(hosts, donors, strict=True))
        need(outcome.raw_squared == exact_raw, 'exact-original-dose-census')
        raw_cap = min(exact_raw)
        self.calls += outcome.evaluations
        self.searches += outcome.searches
        self.commitment.update(f'{coordinate}|{stratum}|{view}|{outcome.status}|{outcome.target_percent}\n'.encode('ascii'))
        all_writes = tuple(w for group in outcome.writes for w in group)
        need(len(outcome.writes) == 2 and all(len(group) == 3 for group in outcome.writes),
             'exact-two-layout-three-direction-rectangle')
        if key == 'matched_positive_pairs':
            need(outcome.target_percent in match.TARGET_PERCENTS and raw_cap > 0
                 and outcome.target_squared == (raw_cap*outcome.target_percent**2)//10000,
                 'exact-chosen-common-target')
            energies = [w.squared for w in all_writes]
            lo, hi = min(energies), max(energies)
            need(0 < lo <= hi <= outcome.target_squared and 10000*outcome.target_squared <= 10201*lo,
                 'exact-paired-six-way-norm-bound')
            rounded_up = (NANO*hi + lo-1)//lo
            self.cut_max = rounded_up if self.cut_max is None else max(rounded_up, self.cut_max)
            self.targets[str(outcome.target_percent)] += 1
        else:
            need(outcome.target_percent is None and (raw_cap == 0) == (key == 'zero_original_cap_pairs')
                 and outcome.target_squared == raw_cap,
                 'paired-nonmatch-typed-cap')
        position = 'early' if coordinate <= 51 else 'late'
        for l, layout in enumerate(LAYOUTS):
            for a, arm in enumerate(PHYSICAL_ARMS):
                row = outcome.writes[l][a]
                moments = self.cells[f'{layout}:{position}'][arm]
                moments['original_active_norm'].add(as_norm(exact_raw[l]))
                moments['issued_norm'].add(as_norm(row.squared))
                moments['alpha'].add(row.alpha/match.DEN)
                if key == 'matched_positive_pairs':
                    cosine_sq_scaled, angle, radial = exact_issued(row, hosts[l], donors[l],
                                                                  maps[a-1] if a else None, exact_raw[l])
                    self.cos_min = cosine_sq_scaled if self.cos_min is None else min(cosine_sq_scaled, self.cos_min)
                    moments['direction_cosine'].add(angle)
                    moments['radial_dot'].add(radial)
                else:
                    need(row.alpha == row.squared == 0 and np.array_equal(row.words, hosts[l]),
                         'all-six-issued-host-bits-on-nonmatch')
                    moments['radial_dot'].add(0.0)
                self.commitment.update(row.alpha.to_bytes(4, 'little'))
                self.commitment.update(row.words.tobytes())

    def seal(self, families):
        grouped = int(families)//8*len(ROWS)*BATCH
        need(families in ROLES.values() and self.families_seen == families
             and self.total['pairs_total'] == families*len(ROWS)*BATCH
             and all(v['pairs_total'] == families*BATCH for v in self.by_coordinate.values())
             and all(v['pairs_total'] == grouped for v in self.by_stratum.values()),
             'complete-coordinate-and-balanced-stratum-denominators')
        yes = self.total['matched_positive_pairs']
        needed = sum(self.targets.values())
        need(yes == needed and (self.cut_max is None) == (self.cos_min is None) == (yes == 0),
             'positive-check-denominators')
        need(all(row['pairs_total'] == sum(row[k] for k in STATUS.values())
                 for row in (self.total, *self.by_coordinate.values(), *self.by_stratum.values()))
             and all(sum(row[k] for row in census.values()) == self.total[k]
                     for census in (self.by_coordinate, self.by_stratum) for k in self.total),
             'exact-matched-zero-miss-census-partitions')
        if yes:
            need(NANO <= self.cut_max <= 1_020_100_000 and 960_400_000 <= self.cos_min <= NANO,
                 'exact-outward-numeric-norm-and-alignment-envelope')
        coord = all(100*t['matched_positive_pairs'] >= 95*t['pairs_total'] for t in self.by_coordinate.values())
        stratum = all(100*t['matched_positive_pairs'] >= 90*t['pairs_total'] for t in self.by_stratum.values())
        lanes = {}
        for label, arm_rows in self.cells.items():
            layout, position = label.split(':')
            arms = {a: {k: m.safe() for k,m in values.items()} for a,values in arm_rows.items()}
            for arms_stats in arms.values():
                need(all(arms_stats[k]['count'] == 56*families for k in METRICS if k != 'direction_cosine'),
                     'complete-lane-arm-moment-denominators')
                need(arms_stats['direction_cosine']['count'] == sum(self.by_coordinate[str(i)]['matched_positive_pairs']
                                                                  for i in BANDS[position]),
                     'complete-positive-alignment-census')
            lanes[label] = {'layout': layout, 'position': position, 'rows_per_arm': 56*families,
                            'fragment': 'menu' if layout == position else 'neutral', 'arms': arms}
        return self.total | {'by_absolute_coordinate': self.by_coordinate, 'by_source_stratum': self.by_stratum,
                             'target_percent_counts': self.targets, 'by_layout_position': lanes,
                             'source_stratum_order_sha256': self.stratum_order.hexdigest(),
                             'cohort_sha256': self.commitment.hexdigest(), 'renderer_evaluations': self.calls,
                             'fallback_direction_searches': self.searches,
                             'engagement': {'minimum_coordinate_fraction': [95, 100], 'minimum_stratum_fraction': [90, 100],
                                            'each_coordinate_pass': coord, 'each_stratum_pass': stratum, 'pass': coord and stratum},
                             'checks': {'matched_issued_writes': 6*yes,
                                        'simultaneous_noop_issued_writes': 6*(self.total['pairs_total']-yes),
                                        'maximum_cross_ratio_squared_ceiling_1e9': self.cut_max,
                                        'minimum_direction_cosine_squared_floor_1e9': self.cos_min,
                                        'all_exact_issued_writes_rechecked_before_scoring': True}}


@dataclass(frozen=True)
class Prepared:
    role: str
    family: str
    hosts: np.ndarray
    issued: np.ndarray

    def operands(self, layout, position, treatment):
        need(type(layout) is int and 0 <= layout < 2 and position in BANDS
             and treatment in (*PHYSICAL_ARMS, 'same-world'), 'registered-one-band-action')
        expected = self.hosts[layout]
        if treatment == 'same-world':
            selected = np.take(expected, BANDS[position], axis=1)
        else:
            start = POSITIONS.index(position)*7
            selected = self.issued[layout, PHYSICAL_ARMS.index(treatment), :, start:start+7]
        return expected, np.ascontiguousarray(selected)


def prepare(role, family, captures, stratum, audit, bound):
    need(type(captures) is np.ndarray and captures.shape == (2, *FULL_SHAPE) and e632.finite_bf16(captures),
         'complete-two-layout-bf16-capture')
    paired = captures.reshape(2, 2, 2, 2, WIDTH, HIDDEN)
    need(np.array_equal(paired[:, :, 0, :, :QUERY_START], paired[:, :, 1, :, :QUERY_START]),
         'cross-query-prefix-bits')
    need(np.array_equal(paired[0, :, :, :, :ROWS[0]], paired[1, :, :, :, :ROWS[0]]),
         'cross-layout-prefix-bits')
    hosts = np.array(captures, dtype='<u2', order='C', copy=True)
    issued = np.empty((2, len(PHYSICAL_ARMS), BATCH, len(ROWS), HIDDEN), dtype='<u2')
    audit.begin_family(role, family, stratum, hosts)
    for local, position in enumerate(ROWS):
        bound()
        maps = match.maps_for(role, family, position)
        for order, sign in maps:
            audit.commitment.update(order.tobytes())
            audit.commitment.update(sign.tobytes())
        for view in range(BATCH):
            within = (hosts[0,view,position], hosts[1,view,position])
            donors = (hosts[0,view^1,position], hosts[1,view^1,position])
            selected = match.match_pair(within, donors, maps)
            audit.add(selected, within, donors, maps, position, stratum, view)
            for layout, group in enumerate(selected.writes):
                for action, edit in enumerate(group):
                    issued[layout,action,view,local] = edit.words
    bound()
    hosts.flags.writeable = issued.flags.writeable = False
    return Prepared(role, family, hosts, issued)

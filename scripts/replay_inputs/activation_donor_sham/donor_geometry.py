"""Outcome-free candidate admission on exact finite BF16 K/V projections."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction as Q
from hashlib import sha256
from math import isqrt
import json


UNIT_POWER = 133
UNIT = 2**UNIT_POWER
STUDY = 'kam-e521-native-donor-sham-generated-v1'
SLOTS = 6
DONOR_COUNT = 16
GRID = 256
MIN_RATIO = 128
RADIAL_TOL = Q(1, 40)


def units(bits):
    if type(bits) is not int or not 0 <= bits <= 65535:
        raise ValueError('e521-invalid-or-nonfinite-BF16')
    exponent = (bits >> 7) & 255
    fraction = bits & 127
    if exponent == 255:
        raise ValueError('e521-invalid-or-nonfinite-BF16')
    magnitude = fraction if exponent == 0 else (128 + fraction) << (exponent - 1)
    return -magnitude if bits & 32768 else magnitude


POSITIVE = tuple(units(word) for word in range(0x7f80))


def exact_bf16_round(numerator, denominator=1):
    """Return a rounded represented coefficient at unit 2**-133."""
    if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
        raise ValueError('e521-invalid-exact-dyadic')
    if abs(numerator) > POSITIVE[-1] * denominator:
        raise ValueError('e521-outside-finite-bracket')
    if denominator == 1:
        i = bisect_left(POSITIVE, abs(numerator))
    else:
        i = bisect_left(POSITIVE, Q(abs(numerator), denominator))
    upper = POSITIVE[i] * denominator
    absolute = abs(numerator)
    if upper == absolute:
        choice = i
    else:
        lower = POSITIVE[i - 1] * denominator
        left = absolute - lower
        right = upper - absolute
        choice = i - 1 if left < right or (left == right and i % 2 == 1) else i
    return POSITIVE[choice] if numerator >= 0 else -POSITIVE[choice]


@dataclass(frozen=True)
class Projection:
    key: tuple
    value: tuple

    @classmethod
    def from_bits(cls, key, value):
        return cls(*(tuple(tuple(units(word) for word in slot) for slot in tensor) for tensor in (key, value)))

    def channels(self):
        return self.key, self.value

    def __post_init__(self):
        for channel in self.channels():
            for slot in channel:
                for coordinate in slot:
                    if type(coordinate) is not int or exact_bf16_round(coordinate)!=coordinate:
                        raise ValueError('e521-exact-represented-source-projection')


@dataclass(frozen=True)
class Donor:
    family: str
    address: str
    shape_key: str
    attached: Projection


@dataclass(frozen=True)
class Slice:
    host_sq: int
    edit_sq: int
    radial: int

    @property
    def dose(self):
        return Q(self.edit_sq, self.host_sq)

    @property
    def projection(self):
        return Q(self.radial, self.host_sq)

    @property
    def post_norm_over_host(self):
        return 1 + 2*self.projection + self.dose


@dataclass(frozen=True)
class Geometry:
    channels: tuple
    slots: tuple

    @property
    def joint(self):
        return sum(x.dose for x in self.channels) / 2


def describe(host, endpoint):
    per_channel = []
    per_slot = []
    for baseline, edit in zip(host.channels(), endpoint.channels(), strict=True):
        if not (len(baseline) == len(edit) == SLOTS and all(len(x)==len(y)>0 for x,y in zip(baseline,edit,strict=True))):
            raise ValueError('e521-fixed-six-slot-channel-geometry')
        slices=[]
        for r,z in zip(baseline,edit,strict=True):
            if any(type(x) is not int for x in (*r,*z)):
                raise ValueError('e521-noninteger-activation-wire')
            d=tuple(b-a for a,b in zip(r,z,strict=True))
            row=Slice(sum(x*x for x in r),sum(x*x for x in d),sum(a*b for a,b in zip(r,d,strict=True)))
            if row.host_sq==0:
                raise ValueError('e521-degenerate-host-slice')
            assert row.post_norm_over_host==Q(sum(x*x for x in z),row.host_sq)
            slices.append(row)
        per_slot.extend(slices)
        per_channel.append(Slice(sum(s.host_sq for s in slices),sum(s.edit_sq for s in slices),
                                 sum(s.radial for s in slices)))
    return Geometry(tuple(per_channel),tuple(per_slot))


def qualify(authentic, candidate):
    if any(x.dose==0 for x in authentic.channels):
        return False
    if abs(candidate.joint-authentic.joint)>authentic.joint/10:
        return False
    slices=zip(authentic.channels+authentic.slots,candidate.channels+candidate.slots,strict=True)
    for i, (original, other) in enumerate(slices):
        limit = 10 if i < len(authentic.channels) else 5
        if (abs(other.dose-original.dose)>original.dose/limit or
                abs(other.projection-original.projection)>RADIAL_TOL):
            return False
        assert abs(other.post_norm_over_host-original.post_norm_over_host)<=2*RADIAL_TOL+original.dose/limit
    return True


def common_ratio(authentic, raw):
    if not (0 < authentic < raw):
        return None
    scaled = GRID*GRID*authentic/raw
    p = isqrt(scaled.numerator // scaled.denominator)
    return p if MIN_RATIO <= p < GRID else None


def interpolate(host, endpoint, p):
    if type(p) is not int or not MIN_RATIO <= p <= GRID:
        raise ValueError('e521-feasible-common-nonextrapolating-ratio')
    result=[]
    for origin, incoming in zip(host.channels(),endpoint.channels(),strict=True):
        slots=[]
        for r,z in zip(origin,incoming,strict=True):
            slots.append(tuple(exact_bf16_round(GRID*x+p*(y-x),GRID) for x,y in zip(r,z,strict=True)))
        result.append(tuple(slots))
    return Projection(*result)


def ordering(host_id, family):
    return sha256(json.dumps([STUDY,host_id,family],ensure_ascii=True,separators=(',',':')).encode('ascii')).digest()


def select_unrelated(host, authentic, donors, *, host_id, address, forbidden_families, shape_key):
    if (len(donors)!=DONOR_COUNT or len({d.family for d in donors})!=DONOR_COUNT or
            not all(type(d.family) is str and d.family for d in donors)):
        raise ValueError('e521-exact-independent-16-donor-opportunities')
    baseline=describe(host,authentic)
    accepted=[]
    candidates=[]
    counts={'different_address_and_shape':0,'failed_unscaled_geometry':0,
            'failed_interpolated_geometry':0,'out_of_range':0,'infeasible_ratio':0,
            'unscaled_available':0,'common_ratio_available':0,
            'authentic_degenerate':any(x.dose==0 for x in baseline.channels)}
    for donor in sorted(donors,key=lambda d:ordering(host_id,d.family)):
        if donor.family in forbidden_families or donor.address==address or donor.shape_key!=shape_key:
            continue
        counts['different_address_and_shape']+=1
        geometry=describe(host,donor.attached)
        candidates.append((donor,geometry))
        if qualify(baseline,geometry):
            accepted.append((donor,GRID,donor.attached))
        else:
            counts['failed_unscaled_geometry']+=1
    if accepted:
        counts['unscaled_available']=len(accepted)
        return accepted[0],counts
    for donor,raw in candidates:
        p=common_ratio(baseline.joint,raw.joint)
        if p is None:
            counts['infeasible_ratio']+=1
            continue
        try:
            scaled=interpolate(host,donor.attached,p)
        except ValueError as error:
            if str(error)!='e521-outside-finite-bracket':
                raise
            counts['out_of_range']+=1
            continue
        if qualify(baseline,describe(host,scaled)):
            accepted.append((donor,p,scaled))
        else:
            counts['failed_interpolated_geometry']+=1
    counts['common_ratio_available']=len(accepted)
    return (accepted[0] if accepted else None),counts

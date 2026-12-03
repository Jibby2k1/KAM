"""Generated-testable represented BF16 common absolute-position dose matching."""

from dataclasses import dataclass
from hashlib import sha256
from math import isqrt

import numpy as np


DEN = 1 << 16
CENTERS = (995, 997, 993, 1000, 990, 1002, 988)
TARGET_PERCENTS = (100, 97, 94, 90)
MAX_COORDS = 4096
ARMS = ('active', 'global-signed', '64-block')
DOMAIN = 'kam-e638-position-sham-v1'


class Stop(ValueError):
    pass


def need(ok, code):
    if not ok:
        raise Stop(code)


def check_words(words):
    need(type(words) is np.ndarray and words.dtype.str == '<u2' and words.ndim == 1
         and 0 < len(words) <= MAX_COORDS and not np.any((words & 0x7f80) == 0x7f80),
         'finite-complete-bf16-word-row')


def expand(words):
    return (words.astype('<u4') << np.uint32(16)).view('<f4')


def round16(arr):
    if not np.isfinite(arr).all():
        return None
    raw = arr.view('<u4')
    out = ((raw + np.uint32(0x7fff) + ((raw >> 16) & 1)) >> 16).astype('<u2')
    return None if np.any((out & 0x7f80) == 0x7f80) else out


def parts(words):
    exponent = ((words >> 7) & 255).astype(np.int64)
    significand = (words & 127) + np.where(exponent == 0, 0, 128)
    signed = np.where(words & 0x8000, -significand, significand).astype(np.int64)
    return signed, np.maximum(exponent-1, 0)


def exact_inner(a, b):
    # Each floating bincount receives small integers. Even if every term falls
    # in one bin, the sum of absolute weights is below 2**28 for 4096 BF16 words.
    am, ae = a
    bm, be = b
    bins = np.bincount(ae+be, weights=am*bm)
    return sum(int(bins[i]) << int(i) for i in np.flatnonzero(bins))


def exact_squared(new, host):
    return exact_inner(new, new)+exact_inner(host, host)-2*exact_inner(new, host)


def exact_direction_match(new, host, direction_head, direction_tail, realized, raw):
    inner = (exact_inner(new, direction_head)-exact_inner(new, direction_tail)
             - exact_inner(host, direction_head)+exact_inner(host, direction_tail))
    return inner > 0 and 2500*inner**2 >= 2401*realized*raw


def maps_for(role, family, position, *, width=4096):
    need(type(role) is str and role in ('commissioning', 'assessment')
         and type(family) is str and len(family) == 64 and all(x in '0123456789abcdef' for x in family)
         and type(position) is int and 45 <= position <= 58 and width%64 == 0 and 64 <= width <= 4096,
         'closed-role-family-absolute-sham-domain')
    result = []
    for name in ('global-signed', 'block'):
        raw = f'{DOMAIN}|{name}|{role}|{family}|{position}'.encode('ascii')
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(sha256(raw).digest()[:16], 'big')))
        if name == 'global-signed':
            ids = rng.permutation(width).astype('<i8')
            signs = (2*rng.integers(0, 2, width, dtype=np.int64)-1).astype(np.int8)
        else:
            ids = np.concatenate([rng.permutation(64)+j for j in range(0, width, 64)]).astype('<i8')
            signs = np.ones(width, np.int8)
        result.append((ids, signs))
    return tuple(result)


def verify_maps(maps, count):
    need(len(maps) == 2 and all(ids.shape == signs.shape == (count,) and ids.dtype.kind in 'iu'
                                and signs.dtype.kind == 'i'
                                and np.array_equal(np.sort(ids), np.arange(count))
                                and np.isin(signs, (-1, 1)).all() for ids, signs in maps)
         and np.array_equal(maps[1][0]//64, np.arange(count)//64) and (maps[1][1] == 1).all(),
         'exact-two-inherited-orthogonal-sham-types')


@dataclass(frozen=True)
class Issued:
    words: np.ndarray
    alpha: int
    squared: int


@dataclass(frozen=True)
class Pair:
    status: str
    writes: tuple
    target_squared: int
    raw_squared: tuple
    evaluations: int
    searches: int
    target_percent: int | None = None


class Ray:
    def __init__(self, host, donor, transform=None):
        self.host, self.donor, self.transform = host, donor, transform
        x, y = expand(host), expand(donor)
        with np.errstate(over='ignore', invalid='ignore'):
            delta = np.subtract(y, x, dtype=np.float32)
        need(np.isfinite(delta).all(), 'nonfinite-raw-fp32-direction')
        self.x, self.y = x, y
        self.head, self.tail = donor, host
        self.ph = parts(host)
        self.host_norm = exact_inner(self.ph, self.ph)
        if transform is not None:
            ids, signs = transform
            self.head = self.head[ids] ^ np.where(signs < 0, 0x8000, 0).astype('<u2')
            self.tail = self.tail[ids] ^ np.where(signs < 0, 0x8000, 0).astype('<u2')
            delta = np.where(signs < 0, -delta[ids], delta[ids])
        self.delta = delta
        self.dh, self.dt = parts(self.head), parts(self.tail)
        self.calls = 0

    def at(self, scale):
        need(type(scale) is int and 0 <= scale <= DEN, 'never-extrapolate-scale')
        self.calls += 1
        if scale == 0:
            return Issued(self.host, 0, 0)
        if self.transform is None and scale == DEN:
            result = self.donor
        else:
            with np.errstate(over='ignore', invalid='ignore'):
                scaled = np.multiply(self.delta, np.float32(scale/DEN), dtype=np.float32)
                y = np.add(self.x, scaled, dtype=np.float32)
            if self.transform is None:
                y = np.clip(y, np.minimum(self.x, self.y), np.maximum(self.x, self.y))
            result = round16(y)
            if result is None:
                return None
        z = parts(result)
        value = exact_inner(z, z)+self.host_norm-2*exact_inner(z, self.ph)
        need(value >= 0, 'exact-nonnegative-represented-energy')
        return Issued(self.host if value == 0 else result, scale, value)

    def acceptable(self, result, target, raw):
        return (result is not None and 0 < result.squared <= target
                and 10000*target <= 10201*result.squared
                and exact_direction_match(parts(result.words), self.ph, self.dh, self.dt, result.squared, raw))

    def match(self, target, raw):
        ideal = isqrt((target*DEN**2)//raw)
        candidates = tuple(dict.fromkeys(min(DEN, (ideal*k+500)//1000) for k in CENTERS))
        cache = {}

        def get(scale):
            if scale not in cache:
                cache[scale] = self.at(scale)
            return cache[scale]

        for scale in candidates:
            attempt = get(scale)
            if self.acceptable(attempt, target, raw):
                return attempt, False
        # Represented norm is monotone on this finite ray. A nonfinite candidate
        # is treated as outside the cap. Alignment need not be monotone.
        low, high = 0, DEN+1
        while high-low > 1:
            scale = (low+high)//2
            attempt = get(scale)
            if attempt is not None and attempt.squared <= target:
                low = scale
            else:
                high = scale
        attempt = get(low)
        return (attempt if self.acceptable(attempt, target, raw) else None), True


def _match_fixed_schedule(hosts, donors, maps, target_percents):
    need(len(hosts) == len(donors) == 2, 'both-layouts-present')
    for row in (*hosts, *donors):
        check_words(row)
    count = len(hosts[0])
    need(all(len(x) == count for x in (*hosts, *donors)), 'same-represented-pair-width')
    verify_maps(maps, count)
    raw = tuple(exact_squared(parts(d), parts(h)) for h, d in zip(hosts, donors, strict=True))
    noops = tuple(tuple(Issued(host, 0, 0) for _ in ARMS) for host in hosts)
    cap = min(raw)
    if not cap:
        need(all(energy or np.array_equal(h, d) for energy, h, d in zip(raw, hosts, donors, strict=True)),
             'original-zero-energy-requires-identical-bf16-payload')
        return Pair('zero-original-cap', noops, cap, raw, 0, 0)
    rays = tuple(tuple(Ray(h, d, transform) for transform in (None, *maps))
                 for h, d in zip(hosts, donors, strict=True))
    calls = searches = 0
    attempted = set()
    for percent in target_percents:
        target = (cap*percent**2)//10000
        if not target or target in attempted:
            continue
        attempted.add(target)
        trials = []
        for workers, energy in zip(rays, raw, strict=True):
            outputs = []
            for worker in workers:
                prior = worker.calls
                result, used_search = worker.match(target, energy)
                calls += worker.calls-prior
                searches += used_search
                if result is None:
                    break
                outputs.append(result)
            if len(outputs) != len(ARMS):
                break
            trials.append(tuple(outputs))
        if len(trials) != 2:
            continue
        flat = tuple(x.squared for layout in trials for x in layout)
        need(0 < max(flat) <= target <= cap and 10000*max(flat) <= 10201*min(flat),
             'exact-cross-layout-and-arm-energy-match')
        return Pair('matched-positive', tuple(trials), target, raw, calls, searches, percent)
    return Pair('no-admitted-prespecified-match', noops, cap, raw, calls, searches)


def match_pair(hosts, donors, maps):
    return _match_fixed_schedule(hosts, donors, maps, TARGET_PERCENTS)

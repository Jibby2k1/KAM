"""Plan a shared live-token suffix from owner-supplied positions, without corpus words."""

from array import array
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import re
from struct import pack


DOMAINS = ("wiki", "code", "math")
MIXTURE = (4, 2, 2)
WINDOW = 513
UPDATES = 256
RANK_DOMAIN = "kam:live-token:continuation:v1:pack-order:"
PIN = re.compile(r"[0-9a-f]{64}")
INT64_MAX = (1 << 63) - 1


def _check_extent(length, width):
    if type(length) is not int or type(width) is not int or not 0 <= length <= INT64_MAX or not 1 <= width <= INT64_MAX:
        raise ValueError("stream length or window width is outside signed int64 positions")


@dataclass(frozen=True)
class LegalStarts:
    length: int
    width: int
    words: bytes

    def __post_init__(self):
        _check_extent(self.length, self.width)
        n = max(0, self.length - self.width + 1)
        if type(self.words) is not bytes or len(self.words) != n or self.words.count(0) + self.words.count(1) != n:
            raise ValueError("the start mask needs exactly one byte-valued bit per in-bounds source start")


def _validated_spans(spans, length):
    for span in spans:
        if not isinstance(span, (tuple, list)) or len(span) != 2:
            raise ValueError("each veto must be a half-open pair of stream positions")
        lo, hi = span
        if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= length:
            raise ValueError("a veto span is empty or lies outside the stream")
        yield lo, hi


def _veto(mask, lo, hi):
    clipped_lo, clipped_hi = max(0, lo), min(len(mask), hi)
    if clipped_lo < clipped_hi:
        mask[clipped_lo:clipped_hi] = bytes(clipped_hi - clipped_lo)


def legal_start_mask(length, width=WINDOW, *, consumed_spans=(), forbidden_occurrences=()):
    """Apply half-open position vetoes and independently attested exact substring occurrences.

    A window touching a consumed endpoint remains legal. An occurrence bans a
    candidate only when the candidate contains the whole occurrence.
    """
    _check_extent(length, width)
    mask = bytearray(b"\x01") * max(0, length - width + 1)
    for lo, hi in _validated_spans(consumed_spans, length):
        _veto(mask, lo - width + 1, hi)
    for lo, hi in _validated_spans(forbidden_occurrences, length):
        _veto(mask, hi - width, lo + 1)
    return LegalStarts(length, width, bytes(mask))


def earliest_finish(mask):
    """Return a largest count of disjoint equal-length windows, in source order."""
    starts = []
    cursor = 0
    while (chosen := mask.words.find(b"\x01", cursor)) != -1:
        starts.append(chosen)
        cursor = chosen + mask.width
    return tuple(starts)


def dynamic_max_count(mask):
    """Check capacity independently through the skip/take recurrence."""
    n = len(mask.words)
    counts = array("q", [0]) * (n + 1)
    for start in range(n - 1, -1, -1):
        skip = counts[start + 1]
        if mask.words[start]:
            take = 1 + counts[min(n, start + mask.width)]
            counts[start] = max(skip, take)
        else:
            counts[start] = skip
    return counts[0]


class InsufficientCapacity(ValueError):
    def __init__(self, capacities, required):
        self.capacities = dict(zip(DOMAINS, capacities, strict=True))
        self.required = dict(zip(DOMAINS, required, strict=True))
        shortages = ", ".join(f"{domain} {self.capacities[domain]}/{self.required[domain]}"
                             for domain in DOMAINS if self.capacities[domain] < self.required[domain])
        super().__init__(f"the fixed content rules leave insufficient positional capacity ({shortages})")


@dataclass(frozen=True)
class SharedPlan:
    admission_spec_sha256: str
    width: int
    steps: int
    capacities: tuple[int, ...]
    starts: tuple[tuple[tuple[int, ...], ...], ...]

    def start_words(self):
        """Canonical signed little-endian int64, domain-major, with no headers."""
        return b"".join(pack(f"<{len(row)}q", *row) for matrix in self.starts for row in matrix)

    @property
    def schedule_sha256(self):
        return sha256(self.start_words()).hexdigest()


def shared_plan(masks, *, admission_spec_sha256, steps=UPDATES, width=WINDOW):
    """Make one 4/2/2 order for every fit after independent per-domain capacity checks."""
    if not isinstance(admission_spec_sha256, str) or PIN.fullmatch(admission_spec_sha256) is None:
        raise ValueError("the frozen admission specification requires a lowercase SHA-256")
    if type(steps) is not int or steps <= 0:
        raise ValueError("the requested number of updates must be positive")
    _check_extent(0, width)
    if not isinstance(masks, Mapping) or set(masks) != set(DOMAINS):
        raise ValueError("the shared plan requires exactly the wiki, code and math start masks")
    packs = []
    for domain in DOMAINS:
        mask = masks[domain]
        if not isinstance(mask, LegalStarts) or mask.width != width:
            raise ValueError("a start mask differs from the plan's registered width")
        chosen = earliest_finish(mask)
        if len(chosen) != dynamic_max_count(mask):
            raise ValueError("independent maximum count disagrees with earliest finish")
        packs.append(chosen)

    capacities = tuple(map(len, packs))
    required = tuple(count * steps for count in MIXTURE)
    if any(capacity < need for capacity, need in zip(capacities, required, strict=True)):
        raise InsufficientCapacity(capacities, required)

    starts = []
    for domain, count, chosen, need in zip(DOMAINS, MIXTURE, packs, required, strict=True):
        prefix = f"{RANK_DOMAIN}{admission_spec_sha256}:{domain}:".encode("ascii")

        def priority(start, prefix=prefix):
            return sha256(prefix + str(start).encode("ascii")).digest(), start

        ranked = sorted(chosen, key=priority)[:need]
        starts.append(tuple(tuple(ranked[i:i + count]) for i in range(0, need, count)))

    return SharedPlan(admission_spec_sha256, width, steps, capacities, tuple(starts))

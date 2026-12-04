"""Owner-local exact token occurrence checks for the continuation source census."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import accumulate
import operator

import numpy as np


MIN_WIDTH = 16
MAX_WIDTH = 128
BASE = 0x9E3779B185EBCA87  # Odd so inversion modulo 2**64 is defined.
_MODULUS = 1 << 64
_CHUNK = 1 << 18
_UINT32 = np.dtype(np.uint32)
_UINT64 = np.dtype(np.uint64)
_INT64 = np.dtype(np.int64)


def _coordinate(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("a position or width must be an integer")
    return operator.index(value)


def _width(value):
    width = _coordinate(value)
    if not MIN_WIDTH <= width <= MAX_WIDTH:
        raise ValueError("unsupported token width")
    return width


def _words(words):
    if not isinstance(words, np.ndarray) or words.ndim != 1 or words.dtype != _UINT32:
        raise TypeError("tokens must be a one-dimensional native uint32 array")
    return words


@dataclass(frozen=True, eq=False)
class TokenTape:
    """A token space and its ordered, nonoverlapping half-open source segments.

    Use a single segment for a native contiguous stream, including its real EOS
    words. Use separate segments for packed source texts that were never joined
    in the input. Gaps are allowed. Keep the supplied words unchanged during use.
    """

    words: np.ndarray
    segments: tuple[tuple[int, int], ...]
    _starts: np.ndarray = field(init=False, repr=False)
    _stops: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        words = _words(self.words)
        segments = tuple((_coordinate(start), _coordinate(stop)) for start, stop in self.segments)
        end = 0
        for start, stop in segments:
            if not end <= start < stop <= len(words):
                raise ValueError("source segments must be positive, sorted and nonoverlapping")
            end = stop
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "_starts", np.fromiter((a for a, _ in segments), dtype=_INT64))
        object.__setattr__(self, "_stops", np.fromiter((b for _, b in segments), dtype=_INT64))

    def _ranges(self, width, start, stop):
        first = self._stops.searchsorted(start, side="right")
        last = self._starts.searchsorted(stop, side="left")
        for left, right in self.segments[first:last]:
            lo = max(start, left)
            hi = min(stop, right) - width + 1
            if lo < hi:
                yield lo, hi  # The left endpoint of an occurrence is in [lo, hi).


@dataclass(frozen=True)
class ReferenceInterval:
    """One independently authorized interval at one width, such as an issued window."""

    tape: TokenTape
    start: int
    stop: int
    width: int

    def __post_init__(self):
        if not isinstance(self.tape, TokenTape):
            raise TypeError("reference interval needs a TokenTape")
        start, stop, width = _coordinate(self.start), _coordinate(self.stop), _width(self.width)
        if not 0 <= start <= stop - width or stop > len(self.tape.words):
            raise ValueError("reference interval does not contain the requested width")
        for name, value in (("start", start), ("stop", stop), ("width", width)):
            object.__setattr__(self, name, value)


def _powers(base, count):
    powers = np.full(count, base, dtype=_UINT64)
    if count:
        powers[0] = 1
        np.multiply.accumulate(powers, out=powers)
    return powers


class _Rolling:
    def __init__(self, words):
        base = int(BASE)
        inverse = pow(base, -1, _MODULUS)
        # S[j] = sum_{i<j} (1+word[i])*base**(-i) over integers modulo 2**64.
        weighted = _powers(inverse, len(words))
        np.add(weighted, np.multiply(weighted, words, dtype=_UINT64), out=weighted)
        self.prefix = np.empty(len(words) + 1, dtype=_UINT64)
        self.prefix[0] = 0
        np.cumsum(weighted, dtype=_UINT64, out=self.prefix[1:])
        del weighted
        self.powers = _powers(base, len(words))

    def at(self, width, starts):
        ends = starts + width
        return (self.prefix[ends] - self.prefix[starts]) * self.powers[ends - 1]


def rolling_fingerprints(words: np.ndarray, width: int) -> np.ndarray:
    """Horner polynomial of 1+uint32 tokens, for each complete start in one segment."""
    words, width = _words(words), _width(width)
    if len(words) < width:
        return np.empty(0, dtype=_UINT64)
    rolling = _Rolling(words)
    return rolling.at(width, np.arange(len(words) - width + 1, dtype=_INT64))


def _validate_tapes(tapes):
    for name, tape in tapes.items():
        if not isinstance(name, str) or not name or not isinstance(tape, TokenTape):
            raise TypeError("expected named TokenTapes")


def _mask(mask, tape):
    if not isinstance(mask, np.ndarray) or mask.dtype != np.dtype(bool) or mask.shape != tape.words.shape:
        raise TypeError("each occurrence mask must be a Boolean array with one slot per token")
    return mask


def _merge_ranges(ranges):
    """Merge only admitted start intervals, never recompute a union of input tokens."""
    pending = None
    for lo, hi in sorted(ranges):
        if pending is None:
            pending = lo, hi
        elif lo <= pending[1]:
            pending = pending[0], max(pending[1], hi)
        else:
            yield pending
            pending = lo, hi
    if pending is not None:
        yield pending


def _chunks(ranges, mask=None):
    for lo, hi in ranges:
        for start in range(lo, hi, _CHUNK):
            stop = min(start + _CHUNK, hi)
            if mask is None:
                yield np.arange(start, stop, dtype=_INT64)
            else:
                kept = np.flatnonzero(mask[start:stop])
                if len(kept):
                    yield kept + start


def _positions(chunks):
    lists = list(chunks)
    return np.concatenate(lists) if lists else np.empty(0, dtype=_INT64)


class _FingerprintIndex:
    """Sorted, compact positions with no per-occurrence token copy."""

    def __init__(self, positioned_tapes, width, rolling):
        self.tapes = [tape for tape, _ in positioned_tapes]
        self.positions = _positions(starts for _, starts in positioned_tapes)
        self.ends = tuple(accumulate(len(starts) for _, starts in positioned_tapes))
        hashes = _positions(rolling(tape).at(width, starts) for tape, starts in positioned_tapes)
        self.order = np.argsort(hashes)
        self.sorted_hashes = hashes[self.order]

    def location(self, index):
        tape_index = bisect_right(self.ends, index)
        offset = self.ends[tape_index - 1] if tape_index else 0
        return tape_index, int(self.positions[index])

    def token_bytes(self, index, width):
        tape_index, start = self.location(index)
        return self.tapes[tape_index].words[start:start + width].tobytes()


def _rolling_cache():
    cache = {}

    def get(tape):
        if tape not in cache:
            cache[tape] = _Rolling(tape.words)
        return cache[tape]

    return get


def _reference_index(references, rolling):
    width = references[0].width
    ranges = defaultdict(list)
    for ref in references:
        ranges[ref.tape].extend(ref.tape._ranges(width, ref.start, ref.stop))
    positioned = []
    for tape, tape_ranges in ranges.items():
        starts = _positions(_chunks(_merge_ranges(tape_ranges)))
        if len(starts):
            positioned.append((tape, starts))
    return _FingerprintIndex(positioned, width, rolling)


def _exact_reference_hits(tape, starts, hashes, index, width, collision_cache):
    left = index.sorted_hashes.searchsorted(hashes)
    possible = np.flatnonzero(left < len(index.order))
    possible = possible[index.sorted_hashes[left[possible]] == hashes[possible]]
    hits = []
    for row in possible:
        start, boundary = int(starts[row]), int(left[row])
        candidate = tape.words[start:start + width].tobytes()
        if candidate == index.token_bytes(int(index.order[boundary]), width):
            hits.append(start)
            continue

        stop = boundary + 1
        if stop == len(index.order) or index.sorted_hashes[stop] != hashes[row]:
            continue
        if boundary not in collision_cache:
            stop = int(index.sorted_hashes.searchsorted(hashes[row], side="right"))
            collision_cache[boundary] = {
                index.token_bytes(int(index.order[other]), width) for other in range(boundary + 1, stop)
            }
        if candidate in collision_cache[boundary]:
            hits.append(start)
    return np.asarray(hits, dtype=_INT64)


def find_reference_matches(tapes, references, *, legal_starts=None):
    """Return {domain: {width: sorted int64 starts}} for exact reference matches.

    A reference occurrence must fit its named interval and a source segment.
    An optional Boolean mask is indexed [domain][width][token_position] and only
    narrows eligibility inside the candidate tape's source segments. Every
    requested width and candidate domain must have a mask if masks are supplied.
    """
    _validate_tapes(tapes)
    grouped = defaultdict(list)
    for reference in references:
        if not isinstance(reference, ReferenceInterval):
            raise TypeError("references must be ReferenceIntervals")
        grouped[reference.width].append(reference)

    if legal_starts is not None:
        if legal_starts.keys() != tapes.keys():
            raise ValueError("candidate mask domains differ from the tape domains")
        for name, tape in tapes.items():
            if legal_starts[name].keys() != grouped.keys():
                raise ValueError("candidate mask widths differ from the reference widths")
            for mask in legal_starts[name].values():
                _mask(mask, tape)

    results = {name: {} for name in tapes}
    rolling = _rolling_cache()
    for width, width_references in sorted(grouped.items()):
        index = _reference_index(width_references, rolling)
        for name, tape in tapes.items():
            matches = []
            if len(index.order):
                mask = legal_starts[name][width] if legal_starts is not None else None
                for starts in _chunks(tape._ranges(width, 0, len(tape.words)), mask):
                    hashes = rolling(tape).at(width, starts)
                    matches.append(_exact_reference_hits(tape, starts, hashes, index, width, {}))
            results[name][width] = _positions(iter(matches))
    return results


@dataclass(frozen=True)
class RepeatResult:
    starts: dict[str, np.ndarray]
    exact_class_count: int


def _equal_hash_buckets(sorted_hashes):
    neighbors = np.flatnonzero(sorted_hashes[1:] == sorted_hashes[:-1])
    if not len(neighbors):
        return
    cuts = np.append(np.flatnonzero(np.diff(neighbors) != 1) + 1, len(neighbors))
    start = 0
    for stop in cuts:
        yield int(neighbors[start]), int(neighbors[stop - 1]) + 2
        start = int(stop)


def _mark_bucket(index, bucket, marked):
    # An exact class needs only one domain and its extreme positions, until a
    # second domain is seen. Once qualified, all occurrences are vetoed.
    span_by_words = {}
    recurrent = set()
    for item in bucket:
        item = int(item)
        words = index.token_bytes(item, MAX_WIDTH)
        if words in recurrent:
            continue
        domain, start = index.location(item)
        previous = span_by_words.get(words)
        if previous is None:
            span_by_words[words] = domain, start, start
        else:
            first_domain, lo, hi = previous
            lo, hi = min(lo, start), max(hi, start)
            if domain != first_domain or hi - lo >= MAX_WIDTH:
                recurrent.add(words)
                del span_by_words[words]
            else:
                span_by_words[words] = first_domain, lo, hi
    if recurrent:
        for item in bucket:
            if index.token_bytes(int(item), MAX_WIDTH) in recurrent:
                marked[item] = True
    return len(recurrent)


def find_repeated_128(tapes, legal_starts) -> RepeatResult:
    """Mark all eligible copies of each exact 128-token class with an eligible pair.

    The pair must occur in different domains or have starts at least 128 apart.
    Supply one Boolean occurrence-start mask per tape. It describes complete
    128-token occurrences contained in any otherwise legal whole candidate
    window. It is independent of the whole-window start mask.
    """
    _validate_tapes(tapes)
    if legal_starts.keys() != tapes.keys():
        raise ValueError("repeat mask domains differ from the tape domains")
    placed = []
    for name, tape in tapes.items():
        mask = _mask(legal_starts[name], tape)
        starts = _positions(_chunks(tape._ranges(MAX_WIDTH, 0, len(tape.words)), mask))
        placed.append((tape, starts))

    index = _FingerprintIndex(placed, MAX_WIDTH, _rolling_cache())
    marked = np.zeros(len(index.order), dtype=bool)
    count = 0
    for left, right in _equal_hash_buckets(index.sorted_hashes):
        count += _mark_bucket(index, index.order[left:right], marked)

    results = {}
    base = 0
    for name, end in zip(tapes, index.ends, strict=True):
        results[name] = index.positions[base:end][marked[base:end]]
        base = end
    return RepeatResult(starts=results, exact_class_count=count)

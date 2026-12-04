"""Join only the registered archive ages and keep future changes in a separate target block."""

from dataclasses import dataclass, field
from hashlib import file_digest, sha256
from math import isclose
import os
from pathlib import Path
import stat

import numpy as np


SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 128, 192, 256)
SITES = 4
HEADS = 4
TOP_K = 4
DIMENSIONS = 2 * SITES * HEADS
MEMBERS = {"offsets", "scores", "top", "logits"}
STATES = tuple((seed, arm, age) for seed in SEEDS for arm in ARMS for age in AGES)
PROFILE_ONLY = frozenset(("offsets", "scores"))
FEATURES = (
    "mean_prompt_width",
    "worst_margin_192", "worst_margin_change_128_192",
    "abs_letter_bias_192", "abs_letter_bias_change_128_192",
    "mean_evidence_null_auc_192", "mean_evidence_null_auc_change_128_192",
    "gold_top4_hit_192", "gold_top4_hit_change_128_192",
    "null_top4_hit_192", "null_top4_hit_change_128_192",
    "raw_distance_settling", "minimax_connection_settling",
)
TARGETS = (
    "worst_margin_change_192_256",
    "gold_minus_null_top4_hit_change_192_256",
    "abs_letter_bias_change_192_256",
    "signed_letter_bias_change_192_256",
)


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def _hex(value):
    return type(value) is str and len(value) == 64 and all(m in "0123456789abcdef" for m in value)


@dataclass(frozen=True)
class SourceArchive:
    name: str
    widths: tuple[int, ...]
    pairs: np.ndarray = field(repr=False)
    strata: np.ndarray = field(repr=False)
    masks: tuple[tuple[np.ndarray, np.ndarray], ...] = field(repr=False)
    tapes: dict[tuple[int, str, int], tuple[Path, str]] = field(repr=False)
    projection_sha256: str = ""
    role_sha256: str = ""

    def __post_init__(self):
        require(len(self.widths) % 2 == 0 and all(type(w) is int and TOP_K <= w < 32768 for w in self.widths),
                "native view widths are invalid")
        require(isinstance(self.pairs, np.ndarray) and self.pairs.ndim == 2 and self.pairs.shape[1] == 2
                and self.pairs.dtype.kind in "iu" and np.all(self.pairs >= 0) and np.all(self.pairs < len(self.widths))
                and len(np.unique(self.pairs)) == self.pairs.size and len(self.pairs) > 1
                and self.strata.shape == self.pairs.shape[:1] and self.strata.dtype == np.uint8
                and np.all(self.strata <= 1), "archived mirrored family order or strata differ")
        require(set(self.tapes) == set(STATES) and all(_hex(pin) for _, pin in self.tapes.values())
                and len({pin for _, pin in self.tapes.values()}) == len(STATES),
                "complete distinct matched-state archive required")
        require(len(self.masks) == len(self.widths) and _hex(self.projection_sha256) and _hex(self.role_sha256),
                "archive mask axis or receipt commitment differs")
        for a, b in self.pairs:
            first, second = self.masks[a], self.masks[b]
            require(tuple(map(len, first)) == tuple(map(len, second)), "mirrored mask cardinality differs")
            for view in (a, b):
                gold, null = self.masks[view]
                for positions in (gold, null):
                    require(positions.dtype.kind in "iu" and positions.ndim == 1 and len(positions) > 0
                            and np.all(np.diff(positions.astype(np.int64)) > 0)
                            and np.all(positions >= 0) and np.all(positions < self.widths[view]),
                            "an admitted mirror has malformed source positions")
                require(not np.intersect1d(gold, null).size, "annotated and same-article masks overlap")

    def alignment(self):
        digest = sha256()
        digest.update(f"kam-geometry-lead-v1:{self.name}:{self.projection_sha256}:{self.role_sha256}:".encode("ascii"))
        digest.update(self.pairs.astype("<i8").tobytes())
        digest.update(self.strata.tobytes())
        for key in STATES:
            digest.update(self.tapes[key][1].encode("ascii"))
        return digest.hexdigest()


@dataclass(frozen=True)
class EarlyGeometry:
    profiles: np.ndarray = field(repr=False)
    folds: tuple[np.ndarray, np.ndarray] = field(repr=False)
    scales: np.ndarray = field(repr=False)
    max_pair_errors: np.ndarray = field(repr=False)
    projection_sha256: str


@dataclass(frozen=True)
class JoinedBlock:
    name: str
    columns: tuple[str, ...]
    values: np.ndarray = field(repr=False)
    alignment_sha256: str


def read_state(archive, seed, arm, age, phase):
    """Enforce member- and age-level role boundaries before touching a file."""
    if phase == "features" and age == 64:
        requested = PROFILE_ONLY
    elif (phase == "features" and age in (128, 192)) or (phase == "targets" and age in (192, 256)):
        requested = MEMBERS
    else:
        raise ValueError("this age is outside the sealed feature or target role")
    path, digest = archive.tapes[seed, arm, age]
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "the native tape lost owner custody")
        require(file_digest(stream, "sha256").hexdigest() == digest, "native tape differs from its sealed digest")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            require(len(data.files) == len(MEMBERS) and set(data.files) == MEMBERS,
                    "unexpected native tape member inventory")
            arrays = {name: data[name] for name in sorted(requested)}
    return arrays


def validate_state(arrays, widths, *, outcomes):
    n = len(widths)
    offsets = np.concatenate(([0], np.cumsum(widths, dtype=np.int64)))
    require(set(arrays) == (MEMBERS if outcomes else PROFILE_ONLY)
            and arrays["offsets"].dtype == np.int32 and np.array_equal(arrays["offsets"], offsets)
            and arrays["scores"].dtype == np.float32
            and arrays["scores"].shape == (offsets[-1], SITES, HEADS) and np.isfinite(arrays["scores"]).all(),
            "archive represented score tape or original logical offsets differ")
    if outcomes:
        require(arrays["top"].dtype == np.int16 and arrays["top"].shape == (n, SITES, HEADS, TOP_K)
                and arrays["logits"].dtype == np.float32 and arrays["logits"].shape == (n, 2)
                and np.isfinite(arrays["logits"]).all(), "physical top-four or option logits differ in geometry")
    return offsets


def _profile(scores, gold, null):
    positive, negative = scores[gold][:, None], scores[null][None, :]
    wins = np.count_nonzero(positive > negative, axis=(0, 1))
    ties = np.count_nonzero(positive == negative, axis=(0, 1))
    return (2 * wins + ties).reshape(-1) / (2 * len(gold) * len(null))


def _hits(scores, selected, gold, null):
    require((selected >= 0).all() and (selected < len(scores)).all()
            and (np.diff(np.sort(selected, axis=-1), axis=-1) > 0).all(), "native top four lost legal distinct positions")
    words = np.take_along_axis(scores.transpose(1, 2, 0), selected, axis=-1)
    cutoff = len(scores) - TOP_K
    highest = np.partition(scores, cutoff, axis=0)[cutoff:].transpose(1, 2, 0)
    require(np.array_equal(np.sort(words, axis=-1), np.sort(highest, axis=-1)),
            "actual selected indices do not match the native highest represented scores")
    return [np.isin(selected, mask).any(axis=-1).sum() for mask in (gold, null)]


def reduce_state(arrays, archive, *, geometry, outcomes):
    offsets = validate_state(arrays, archive.widths, outcomes=outcomes)
    profiles = np.empty((len(archive.pairs), DIMENSIONS), dtype=np.float64) if geometry else None
    hits = np.zeros((len(archive.pairs), 2), dtype=np.int64) if outcomes else None
    for family, pair in enumerate(archive.pairs):
        for slot, view in enumerate(pair):
            scores = arrays["scores"][offsets[view]:offsets[view + 1]]
            gold, null = archive.masks[view]
            if geometry:
                profiles[family, slot * SITES * HEADS:(slot + 1) * SITES * HEADS] = _profile(scores, gold, null)
            if outcomes:
                hits[family] += _hits(scores, arrays["top"][view], gold, null)
    if not outcomes:
        return profiles, None

    represented = arrays["logits"].astype(np.float64)
    m_a, m_b = (represented[:, 1] - represented[:, 0])[archive.pairs].T
    worst = np.minimum(-m_a, m_b)
    signed_bias = (m_a + m_b) / 2
    hit_fraction = hits.astype(np.float64) / (2 * SITES * HEADS)
    measurement = np.column_stack((worst, signed_bias, hit_fraction))
    return profiles, measurement


def _distance_matrix(profile):
    n = len(profile)
    rows, cols = np.triu_indices(n, 1)
    out = np.zeros((n, n), dtype=np.float64)
    out[rows, cols] = out[cols, rows] = np.sqrt(np.square(profile[rows] - profile[cols]).mean(axis=1))
    return out


def _row_rms(matrix):
    return np.sqrt(np.square(matrix).sum(axis=1) / (len(matrix) - 1))


def _geometry_valid(geometry, archive):
    n = len(archive.pairs)
    require(geometry.profiles.shape == (len(SEEDS), len(ARMS), 3, n, DIMENSIONS)
            and geometry.profiles.dtype == np.float64 and np.isfinite(geometry.profiles).all()
            and ((geometry.profiles >= 0) & (geometry.profiles <= 1)).all()
            and geometry.projection_sha256 == archive.projection_sha256
            and geometry.scales.shape == geometry.max_pair_errors.shape == (len(SEEDS), len(ARMS), 2, 2)
            and np.isfinite(geometry.scales).all() and (geometry.scales > 0).all()
            and np.isfinite(geometry.max_pair_errors).all() and (geometry.max_pair_errors >= 0).all(),
            "only the three early ages and their two opposite-fold scales are admitted")
    require(len(geometry.folds) == 2 and all(fold.dtype.kind in "iu" and fold.ndim == 1 and len(fold) > 1
                                              and np.all(np.diff(fold) > 0) for fold in geometry.folds)
            and np.array_equal(np.sort(np.concatenate(geometry.folds)), np.arange(n)),
            "old held-fold membership or complete matched family order differs")


def _settling(geometry, seed, arm, minimax):
    profiles = geometry.profiles[seed, arm]
    result = np.empty((profiles.shape[1], 2), dtype=np.float64)
    for fold_index, held in enumerate(geometry.folds):
        age_distances = [_distance_matrix(state[held]) for state in profiles]
        rows = []
        for transition in range(2):
            scale = geometry.scales[seed, arm, transition, fold_index]
            past, now = scale * age_distances[transition], age_distances[transition + 1]
            residuals = now - past
            require(isclose(float(np.max(np.abs(residuals))),
                            geometry.max_pair_errors[seed, arm, transition, fold_index],
                            rel_tol=5e-14, abs_tol=5e-15), "original raw held strain does not reproduce at an early age")
            connected_past = minimax(past)
            connected_now = minimax(now)
            rows.append(np.column_stack((_row_rms(residuals), _row_rms(connected_now - connected_past))))
        result[held] = rows[0] - rows[1]
    return result


def build_features(archive, geometry, minimax):
    """Returns only past columns and reads no update-256 state member."""
    _geometry_valid(geometry, archive)
    values = np.empty((len(SEEDS), len(ARMS), len(archive.pairs), len(FEATURES)), dtype=np.float64)
    mean_width = np.asarray(archive.widths, dtype=np.float64)[archive.pairs].mean(axis=-1)
    for s, seed in enumerate(SEEDS):
        for a, arm in enumerate(ARMS):
            past = []
            for t, age in enumerate((64, 128, 192)):
                outcomes = age != 64
                state = read_state(archive, seed, arm, age, "features")
                profiles, behavior = reduce_state(state, archive, geometry=True, outcomes=outcomes)
                require(np.array_equal(profiles, geometry.profiles[s, a, t]),
                        "early projected profiles differ from the independently frozen mirrored source join")
                if outcomes:
                    past.append(behavior)
                del state
            left, right = past
            auc1, auc2 = geometry.profiles[s, a, 1:3].mean(axis=-1)
            worst1, signed1, gold1, null1 = left.T
            worst2, signed2, gold2, null2 = right.T
            bias1, bias2 = abs(signed1), abs(signed2)
            values[s, a] = np.column_stack((
                mean_width, worst2, worst2 - worst1, bias2, bias2 - bias1,
                auc2, auc2 - auc1, gold2, gold2 - gold1, null2, null2 - null1,
                _settling(geometry, s, a, minimax),
            ))
    values.setflags(write=False)
    return JoinedBlock(archive.name, FEATURES, values, archive.alignment())


def build_targets(archive):
    """Returns future changes. Call separately after the qualified feature/analysis freeze."""
    values = np.empty((len(SEEDS), len(ARMS), len(archive.pairs), len(TARGETS)), dtype=np.float64)
    for s, seed in enumerate(SEEDS):
        for a, arm in enumerate(ARMS):
            past = []
            for age in (192, 256):
                state = read_state(archive, seed, arm, age, "targets")
                _, measure = reduce_state(state, archive, geometry=False, outcomes=True)
                past.append(measure)
                del state
            (worst1, signed1, gold1, null1), (worst2, signed2, gold2, null2) = (row.T for row in past)
            values[s, a] = np.column_stack((worst2 - worst1, (gold2 - null2) - (gold1 - null1),
                                            abs(signed2) - abs(signed1), signed2 - signed1))
    values.setflags(write=False)
    return JoinedBlock(archive.name, TARGETS, values, archive.alignment())


def require_same_roster(features, targets):
    require(features.name == targets.name and features.alignment_sha256 == targets.alignment_sha256
            and features.columns == FEATURES and targets.columns == TARGETS
            and features.values.shape[:3] == targets.values.shape[:3],
            "feature and target family/checkpoint commitments differ")
